"""Bounded SQLite ledger with durable, atomic idempotency semantics."""

from collections.abc import Callable
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import stat
import time


APPLICATION_ID = 0x43534C31  # CSL1
SCHEMA_VERSION = 1
SQLITE_TIMEOUT = 1.0


class IdempotencyConflict(Exception):
    """The caller reused a live key for a different payload."""


class LedgerUnavailable(Exception):
    """The ledger cannot durably accept this request."""


class Ledger:
    def __init__(self, path: Path, ttl_seconds: int = 86_400, max_rows: int = 50_000):
        self.path = path.absolute()
        self.ttl_seconds = ttl_seconds
        self.max_rows = max_rows

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(f"{self.path.as_uri()}?mode=rw", uri=True,
                                     timeout=SQLITE_TIMEOUT, isolation_level=None)
        try:
            connection.execute("PRAGMA synchronous = FULL")
            connection.execute("PRAGMA trusted_schema = OFF")
        except sqlite3.Error:
            connection.close()
            raise
        return connection

    def initialize(self) -> None:
        try:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(fd)
            permissions = self.path.lstat().st_mode
            if not stat.S_ISREG(permissions) or (os.name == "posix" and permissions & 0o077):
                raise LedgerUnavailable("database must be a private regular file")
            with closing(self._connect()) as connection:
                app_id = connection.execute("PRAGMA application_id").fetchone()[0]
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                existing = connection.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()
                fresh = app_id == version == 0 and existing is None
                if not fresh and (app_id, version) != (APPLICATION_ID, SCHEMA_VERSION):
                    raise LedgerUnavailable("incompatible decision ledger")
                if connection.execute("PRAGMA journal_mode = WAL").fetchone()[0] != "wal":
                    raise LedgerUnavailable("database cannot enable WAL")
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS decisions (
                        key_hash TEXT PRIMARY KEY,
                        request_hash TEXT NOT NULL,
                        response BLOB NOT NULL,
                        expires_at INTEGER NOT NULL
                    ) WITHOUT ROWID"""
                )
                connection.execute("CREATE INDEX IF NOT EXISTS decisions_expiry ON decisions(expires_at)")
                # These schema identifiers are application constants, never caller data.
                connection.execute(f"PRAGMA application_id = {APPLICATION_ID}")
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                connection.execute("DELETE FROM decisions WHERE expires_at <= ?", (int(time.time()),))
                connection.commit()
        except (OSError, sqlite3.Error) as exc:
            raise LedgerUnavailable("unable to initialize decision ledger") from exc

    def ready(self) -> bool:
        """Check open-and-write readiness without leaving a new row behind."""
        try:
            with closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("DELETE FROM decisions WHERE 0")
                connection.rollback()
                return True
        except sqlite3.Error:
            return False

    def resolve(
        self, key_hash: str, request_hash: str, new_response: Callable[[], bytes]
    ) -> tuple[bytes, bool]:
        """Return the committed response, with True if a live entry was replayed."""
        try:
            with closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                now = int(time.time())
                row = connection.execute(
                    "SELECT request_hash, response FROM decisions WHERE key_hash = ? AND expires_at > ?",
                    (key_hash, now),
                ).fetchone()
                if row is not None:
                    if row[0] != request_hash:
                        raise IdempotencyConflict
                    connection.commit()
                    return bytes(row[1]), True

                connection.execute("DELETE FROM decisions WHERE expires_at <= ?", (now,))
                if connection.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] >= self.max_rows:
                    raise LedgerUnavailable("decision ledger at capacity")
                response = new_response()
                connection.execute(
                    "INSERT INTO decisions (key_hash, request_hash, response, expires_at) VALUES (?, ?, ?, ?)",
                    (key_hash, request_hash, response, now + self.ttl_seconds),
                )
                connection.commit()
                return response, False
        except sqlite3.Error as exc:
            raise LedgerUnavailable("unable to write decision ledger") from exc
