"""The managed overlay's local inbox, forwarding outbox, and epoch counter."""

from collections.abc import Iterable
from contextlib import contextmanager
from itertools import islice
import os
from pathlib import Path
import sqlite3
import stat
import time

from .schema import DECISION_ID, MAX_EPOCH, NODE_ID


APPLICATION_ID = 0x504C4F31  # PLO1
SCHEMA_VERSION = 1
MAX_HOPS = 8
MAX_MESSAGE_BYTES = 4096
MAX_PEERS = 64
MAX_DUE = 64


class OverlayInvalid(ValueError):
    """The event or outbox operation is invalid."""


class OverlayConflict(Exception):
    """A retained event ID is bound to different message content."""


class OverlayUnavailable(Exception):
    """The node cannot durably accept this operation."""


def _identifier(value, pattern, name) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise OverlayInvalid(f"Invalid {name}")
    return value


def _integer(value, lower: int, upper: int, name: str) -> None:
    if type(value) is not int or not lower <= value <= upper:
        raise OverlayInvalid(f"{name} must be an integer from {lower} through {upper}")


def _text(message: str) -> None:
    if (not isinstance(message, str) or not message or len(message) > MAX_MESSAGE_BYTES
            or not message.isprintable() or len(message.encode("utf-8")) > MAX_MESSAGE_BYTES):
        raise OverlayInvalid("Message must contain 1 through 4096 bytes of printable text")


def _peers(peer_ids: Iterable[str]) -> tuple[str, ...]:
    if isinstance(peer_ids, (str, bytes)) or not isinstance(peer_ids, Iterable):
        raise OverlayInvalid("Peer selection must be a sequence of identifiers")
    limited = tuple(islice(peer_ids, MAX_PEERS + 1))
    if len(limited) > MAX_PEERS:
        raise OverlayInvalid("Peer selection exceeds the fanout limit")
    return tuple(dict.fromkeys(_identifier(peer, NODE_ID, "peer identifier") for peer in limited))


class OverlayStore:
    """Commit inbox and outbox together before an inbound event can be acknowledged.

    The node runs one outbox consumer. An interrupted delivery may be sent again.
    Receivers deduplicate retained events by ID and content, independently of the
    remaining hop budget on the path that carried each copy.
    """

    def __init__(self, path, *, retention_seconds=86_400, max_events=10_000,
                 max_outbox=20_000, max_attempts=8, clock=time.time):
        _integer(retention_seconds, 1, 604_800, "retention_seconds")
        _integer(max_events, 1, 100_000, "max_events")
        _integer(max_outbox, 1, 100_000, "max_outbox")
        _integer(max_attempts, 1, 16, "max_attempts")
        self.path = Path(path).absolute()
        self.retention_seconds = retention_seconds
        self.max_events = max_events
        self.max_outbox = max_outbox
        self.max_attempts = max_attempts
        self.clock = clock

    @contextmanager
    def _connection(self):
        connection = None
        try:
            connection = sqlite3.connect(f"{self.path.as_uri()}?mode=rw", uri=True, timeout=1.0,
                                         isolation_level=None)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA trusted_schema = OFF")
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA synchronous = FULL")
            yield connection
        except sqlite3.Error as exc:
            raise OverlayUnavailable("Overlay storage is unavailable") from exc
        finally:
            if connection is not None:
                connection.close()

    @contextmanager
    def _transaction(self):
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()

    @staticmethod
    def _schema_is_new(connection) -> bool:
        app_id = connection.execute("PRAGMA application_id").fetchone()[0]
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if (app_id, version) == (APPLICATION_ID, SCHEMA_VERSION):
            return False
        if (app_id, version) == (0, 0) and connection.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone() is None:
            return True
        raise OverlayUnavailable("Incompatible overlay database schema")

    def initialize(self) -> None:
        try:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(fd)
            mode = self.path.lstat().st_mode
            if not stat.S_ISREG(mode) or (os.name == "posix" and mode & 0o077):
                raise OverlayUnavailable("Overlay database must be a private regular file")
        except OSError as exc:
            raise OverlayUnavailable("Unable to open the overlay database") from exc

        with self._connection() as connection:
            self._schema_is_new(connection)
            if connection.execute("PRAGMA journal_mode = WAL").fetchone()[0] != "wal":
                raise OverlayUnavailable("Overlay database could not enable WAL")
            connection.execute("BEGIN IMMEDIATE")
            if self._schema_is_new(connection):
                self._create_schema(connection)
            self._prune(connection, int(self.clock()))
            connection.commit()

    @staticmethod
    def _create_schema(connection) -> None:
        connection.execute("""CREATE TABLE events (
            message_id TEXT PRIMARY KEY,
            message TEXT NOT NULL,
            hops INTEGER NOT NULL CHECK (hops BETWEEN 0 AND 8),
            received_at INTEGER NOT NULL,
            expires_at INTEGER NOT NULL
        ) WITHOUT ROWID""")
        connection.execute("CREATE INDEX events_expiry ON events(expires_at)")
        connection.execute("""CREATE TABLE outbox (
            message_id TEXT NOT NULL REFERENCES events(message_id) ON DELETE CASCADE,
            peer_id TEXT NOT NULL,
            hops INTEGER NOT NULL CHECK (hops BETWEEN 0 AND 7),
            attempts INTEGER NOT NULL CHECK (attempts BETWEEN 0 AND 15),
            next_due INTEGER NOT NULL,
            PRIMARY KEY (message_id, peer_id)
        ) WITHOUT ROWID""")
        connection.execute("CREATE INDEX outbox_due ON outbox(next_due,message_id,peer_id)")
        connection.execute("CREATE TABLE local_epoch (slot INTEGER PRIMARY KEY CHECK (slot = 1), epoch INTEGER NOT NULL)")
        connection.execute("INSERT INTO local_epoch(slot,epoch) VALUES (1,0)")
        connection.execute(f"PRAGMA application_id = {APPLICATION_ID}")
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @staticmethod
    def _prune(connection, now: int) -> None:
        connection.execute("DELETE FROM events WHERE expires_at <= ?", (now,))

    def ready(self) -> bool:
        try:
            with self._connection() as connection:
                if self._schema_is_new(connection):
                    return False
                connection.execute("BEGIN IMMEDIATE")
                epoch = connection.execute("SELECT epoch FROM local_epoch WHERE slot = 1").fetchone()
                connection.execute("SELECT 1 FROM outbox LIMIT 1")
                connection.rollback()
                return epoch is not None
        except OverlayUnavailable:
            return False

    def next_epoch(self) -> int:
        with self._transaction() as connection:
            row = connection.execute("SELECT epoch FROM local_epoch WHERE slot = 1").fetchone()
            if row is None or not 0 <= row["epoch"] < MAX_EPOCH:
                raise OverlayUnavailable("Node epoch counter is unavailable")
            epoch = row["epoch"] + 1
            connection.execute("UPDATE local_epoch SET epoch = ? WHERE slot = 1", (epoch,))
            return epoch

    def record(self, message_id: str, message: str, hops: int, peer_ids: Iterable[str]) -> bool:
        """Return True on a durable new event; a retained retry returns False."""
        _identifier(message_id, DECISION_ID, "message identifier")
        _text(message)
        _integer(hops, 0, MAX_HOPS, "hops")
        peers = _peers(peer_ids)
        if not hops:
            peers = ()
        with self._transaction() as connection:
            now = int(self.clock())
            retained = connection.execute("SELECT message FROM events WHERE message_id = ? AND expires_at > ?",
                                          (message_id, now)).fetchone()
            if retained is not None:
                if retained["message"] != message:
                    raise OverlayConflict("Message identifier is bound to different content")
                return False

            self._prune(connection, now)
            if connection.execute("SELECT COUNT(*) FROM events").fetchone()[0] >= self.max_events:
                raise OverlayUnavailable("Overlay event capacity reached")
            if peers and connection.execute("SELECT COUNT(*) FROM outbox").fetchone()[0] + len(peers) > self.max_outbox:
                raise OverlayUnavailable("Overlay outbox capacity reached")
            connection.execute("INSERT INTO events(message_id,message,hops,received_at,expires_at) VALUES (?,?,?,?,?)",
                               (message_id, message, hops, now, now + self.retention_seconds))
            connection.executemany("INSERT INTO outbox(message_id,peer_id,hops,attempts,next_due) VALUES (?,?,?,0,?)",
                                   ((message_id, peer, hops - 1, now) for peer in peers))
            return True

    def lookup(self, message_id: str) -> dict | None:
        _identifier(message_id, DECISION_ID, "message identifier")
        with self._connection() as connection:
            row = connection.execute(
                "SELECT message_id,message,hops,received_at FROM events WHERE message_id = ? AND expires_at > ?",
                (message_id, int(self.clock())),
            ).fetchone()
            return dict(row) if row is not None else None

    def due(self, limit: int = 16) -> list[dict]:
        _integer(limit, 1, MAX_DUE, "due limit")
        with self._transaction() as connection:
            now = int(self.clock())
            self._prune(connection, now)
            rows = connection.execute("""SELECT outbox.message_id,events.message,outbox.hops,peer_id,attempts
                FROM outbox JOIN events USING (message_id) WHERE next_due <= ?
                ORDER BY next_due,outbox.message_id,peer_id LIMIT ?""", (now, limit))
            return [dict(row) for row in rows]

    def sent(self, message_id: str, peer_id: str) -> bool:
        _identifier(message_id, DECISION_ID, "message identifier")
        _identifier(peer_id, NODE_ID, "peer identifier")
        with self._transaction() as connection:
            result = connection.execute("DELETE FROM outbox WHERE message_id = ? AND peer_id = ?", (message_id, peer_id))
            return result.rowcount == 1

    def retry(self, message_id: str, peer_id: str) -> bool:
        """Return True when the delivery remains queued after a failed attempt."""
        _identifier(message_id, DECISION_ID, "message identifier")
        _identifier(peer_id, NODE_ID, "peer identifier")
        with self._transaction() as connection:
            now = int(self.clock())
            row = connection.execute("""SELECT attempts,expires_at FROM outbox JOIN events USING (message_id)
                WHERE message_id = ? AND peer_id = ?""", (message_id, peer_id)).fetchone()
            if row is None:
                return False
            attempts = row["attempts"] + 1
            next_due = now + min(1 << row["attempts"], 300)
            if attempts >= self.max_attempts or next_due >= row["expires_at"]:
                connection.execute("DELETE FROM outbox WHERE message_id = ? AND peer_id = ?", (message_id, peer_id))
                return False
            connection.execute("UPDATE outbox SET attempts = ?, next_due = ? WHERE message_id = ? AND peer_id = ?",
                               (attempts, next_due, message_id, peer_id))
            return True
