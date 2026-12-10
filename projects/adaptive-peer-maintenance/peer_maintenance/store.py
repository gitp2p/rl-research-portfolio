"""Transactional leases, replay-safe feedback, and isolated learning state."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import time
from uuid import uuid4

from .policy import BUDGETS, MODES, Estimate, choose_budget, state_key, update_estimate
from .schema import InvalidInput, parse_feedback, parse_lease, validate_node_id


APPLICATION_ID = 0x504C5431  # PLT1
SCHEMA_VERSION = 1
SQLITE_TIMEOUT = 1.0
MAX_NODES = 512


class Conflict(Exception):
    """A request conflicts with the recorded decision or feedback."""


class Unavailable(Exception):
    """Durable storage cannot safely complete the request."""


def _json(value) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _digest(value) -> str:
    return hashlib.sha256(_json(value).encode("ascii")).hexdigest()


class Store:
    """Use a private WAL database; no model update escapes its feedback transaction."""

    def __init__(self, db_path, *, mode="baseline", max_budget=4, ttl_seconds=30,
                 retention_seconds=86_400, max_rows=10_000, clock=time.time):
        if mode not in MODES or type(max_budget) is not int or not 0 <= max_budget <= BUDGETS[-1]:
            raise ValueError("Invalid maintenance operating mode or maximum budget")
        if (type(ttl_seconds) is not int or type(retention_seconds) is not int
                or not 1 <= ttl_seconds <= 3_600 or not ttl_seconds <= retention_seconds <= 604_800):
            raise ValueError("Invalid lease lifetime or retention window")
        if type(max_rows) is not int or not 1 <= max_rows <= 100_000:
            raise ValueError("Invalid decision ledger capacity")
        self.path = Path(db_path).absolute()
        self.mode = mode
        self.max_budget = max_budget
        self.ttl_seconds = ttl_seconds
        self.retention_seconds = retention_seconds
        self.max_rows = max_rows
        self.clock = clock

    @contextmanager
    def _connection(self):
        connection = None
        try:
            connection = sqlite3.connect(f"{self.path.as_uri()}?mode=rw", uri=True,
                                         timeout=SQLITE_TIMEOUT, isolation_level=None)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA trusted_schema = OFF")
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA synchronous = FULL")
            yield connection
        except sqlite3.Error as exc:
            raise Unavailable("Maintenance storage is unavailable") from exc
        finally:
            if connection is not None:
                connection.close()

    @contextmanager
    def _transaction(self):
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()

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
                raise Unavailable("Decision database must be a private regular file")
        except OSError as exc:
            raise Unavailable("Unable to open the decision database") from exc

        with self._connection() as connection:
            self._schema_is_new(connection)
            if connection.execute("PRAGMA journal_mode = WAL").fetchone()[0] != "wal":
                raise Unavailable("Decision database could not enable WAL")
            connection.execute("BEGIN IMMEDIATE")
            if self._schema_is_new(connection):
                self._create_schema(connection)
            self._prune(connection, int(self.clock()))
            connection.commit()

    @staticmethod
    def _schema_is_new(connection) -> bool:
        app_id = connection.execute("PRAGMA application_id").fetchone()[0]
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if (app_id, version) == (APPLICATION_ID, SCHEMA_VERSION):
            return False
        if (app_id, version) == (0, 0) and connection.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone() is None:
            return True
        raise Unavailable("Incompatible maintenance database schema")

    @staticmethod
    def _create_schema(connection) -> None:
        connection.execute("""CREATE TABLE nodes (
            node_id TEXT PRIMARY KEY,
            last_epoch INTEGER NOT NULL
        ) WITHOUT ROWID""")
        connection.execute("""CREATE TABLE decisions (
            decision_id TEXT PRIMARY KEY,
            node_id TEXT NOT NULL REFERENCES nodes(node_id),
            epoch INTEGER NOT NULL,
            request_hash TEXT NOT NULL,
            response TEXT NOT NULL,
            state_key INTEGER NOT NULL,
            neighbors INTEGER NOT NULL,
            budget INTEGER NOT NULL CHECK (budget IN (0,1,2,4)),
            retained_until INTEGER NOT NULL,
            feedback_hash TEXT,
            feedback_response TEXT,
            UNIQUE (node_id, epoch)
        ) WITHOUT ROWID""")
        connection.execute("CREATE INDEX decisions_retention ON decisions(retained_until)")
        connection.execute("""CREATE TABLE estimates (
            node_id TEXT NOT NULL REFERENCES nodes(node_id),
            state_key INTEGER NOT NULL CHECK (state_key BETWEEN 0 AND 191),
            budget INTEGER NOT NULL CHECK (budget IN (0,1,2,4)),
            value REAL NOT NULL CHECK (value BETWEEN -5.0 AND 5.0),
            count INTEGER NOT NULL CHECK (count BETWEEN 1 AND 1000000),
            PRIMARY KEY (node_id,state_key,budget)
        ) WITHOUT ROWID""")
        connection.execute(f"PRAGMA application_id = {APPLICATION_ID}")
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @staticmethod
    def _prune(connection, now) -> None:
        connection.execute("DELETE FROM decisions WHERE retained_until <= ?", (now,))

    def ready(self) -> bool:
        try:
            with self._connection() as connection:
                if connection.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID:
                    return False
                if connection.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                    return False
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("DELETE FROM decisions WHERE 0")
                connection.rollback()
                return True
        except Unavailable:
            return False

    @staticmethod
    def _estimates(connection, node_id, key) -> dict[int, Estimate]:
        rows = connection.execute("SELECT budget,value,count FROM estimates WHERE node_id = ? AND state_key = ?",
                                  (node_id, key))
        return {row["budget"]: Estimate(row["value"], row["count"]) for row in rows}

    @staticmethod
    def _reserve_epoch(connection, node_id, epoch) -> None:
        row = connection.execute("SELECT last_epoch FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
        if row is None:
            if connection.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] >= MAX_NODES:
                raise Unavailable("Node watermark capacity reached")
            connection.execute("INSERT INTO nodes(node_id,last_epoch) VALUES (?,?)", (node_id, epoch))
        else:
            if epoch <= row["last_epoch"]:
                raise Conflict("Lease epoch is stale")
            connection.execute("UPDATE nodes SET last_epoch = ? WHERE node_id = ?", (epoch, node_id))

    def lease(self, node_id, payload) -> dict:
        node_id = validate_node_id(node_id)
        request = parse_lease(payload)
        request_hash = _digest(payload)
        key = state_key(request.state)

        with self._transaction() as connection:
            now = int(self.clock())
            prior = connection.execute(
                "SELECT request_hash,response FROM decisions WHERE node_id = ? AND epoch = ? AND retained_until > ?",
                (node_id, request.epoch, now),
            ).fetchone()
            if prior is not None:
                if prior["request_hash"] != request_hash:
                    raise Conflict("This epoch already has a different snapshot")
                return json.loads(prior["response"])

            self._prune(connection, now)
            self._reserve_epoch(connection, node_id, request.epoch)
            if connection.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] >= self.max_rows:
                raise Unavailable("Decision ledger capacity reached")
            estimates = self._estimates(connection, node_id, key) if self.mode == "adaptive" else {}
            budget, source = choose_budget(request.state, self.max_budget, self.mode, estimates)
            decision_id = str(uuid4())
            response = {"schema_version": 1, "decision_id": decision_id, "node_id": node_id,
                        "epoch": request.epoch, "expires_at": now + self.ttl_seconds,
                        "budget": budget, "source": source}
            connection.execute(
                """INSERT INTO decisions(decision_id,node_id,epoch,request_hash,response,state_key,neighbors,budget,
                                         retained_until) VALUES (?,?,?,?,?,?,?,?,?)""",
                (decision_id, node_id, request.epoch, request_hash, _json(response), key, request.state.neighbors,
                 budget, now + self.retention_seconds),
            )
            return response

    def _learn(self, connection, row, observed) -> None:
        current = self._estimates(connection, row["node_id"], row["state_key"])
        following = self._estimates(connection, row["node_id"], state_key(observed.next_state))
        updated = update_estimate(current.get(row["budget"], Estimate()), row["neighbors"], observed,
                                  following, self.max_budget)
        connection.execute(
            """INSERT INTO estimates(node_id,state_key,budget,value,count) VALUES (?,?,?,?,?)
               ON CONFLICT(node_id,state_key,budget) DO UPDATE SET value=excluded.value,count=excluded.count""",
            (row["node_id"], row["state_key"], row["budget"], updated.value, updated.count),
        )

    def feedback(self, node_id, payload) -> dict:
        node_id = validate_node_id(node_id)
        observed = parse_feedback(payload)
        feedback_hash = _digest(payload)
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM decisions WHERE node_id = ? AND decision_id = ? AND retained_until > ?",
                (node_id, observed.decision_id, int(self.clock())),
            ).fetchone()
            if row is None:
                raise Conflict("Decision is unavailable for feedback")
            if row["feedback_hash"] is not None:
                if row["feedback_hash"] != feedback_hash:
                    raise Conflict("This decision already has different feedback")
                return json.loads(row["feedback_response"])

            if observed.applied_budget > row["budget"]:
                raise InvalidInput("Applied budget exceeds the lease")
            learned = observed.applied_budget == row["budget"]
            if learned:
                self._learn(connection, row, observed)
            response = {"schema_version": 1, "decision_id": observed.decision_id, "recorded": True,
                        "learned": learned}
            connection.execute("UPDATE decisions SET feedback_hash = ?, feedback_response = ? WHERE decision_id = ?",
                               (feedback_hash, _json(response), observed.decision_id))
            return response
