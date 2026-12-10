"""Node hook for leased, bounded optional overlay maintenance (Linux and macOS)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import fcntl
from hashlib import sha256
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import ipaddress
import json
import os
from pathlib import Path
import re
import sqlite3
import ssl
import stat
import time
from urllib.parse import urlsplit

from .policy import BUDGETS
from .schema import DECISION_ID, MAX_COUNTER, MAX_EPOCH, NODE_ID, parse_state

_TOKEN = re.compile(r"[A-Za-z0-9._~+/=-]{32,256}")
_SOURCES = ("baseline", "guardrail", "adaptive")
_MAX_RESPONSE = 8192
_JOURNAL_ID = 0x504C4147  # PLAG


@dataclass(frozen=True)
class ExecutionLease:
    decision_id: str
    epoch: int
    budget: int
    expires_at: int


@dataclass(frozen=True)
class MaintenanceOutcome:
    applied_budget: int
    successful_repairs: int
    control_messages: int
    next_state: Mapping[str, int]


@dataclass(frozen=True)
class RoundResult:
    status: str
    epoch: int
    decision_id: str | None = None
    budget: int = 0
    learned: bool | None = None


class _ControllerError(Exception):
    def __init__(self, status: int | None = None):
        super().__init__("controller did not accept the request")
        self.status = status


class _JournalBusy(Exception):
    pass


def _check_int(value, maximum, minimum=0):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("integer field is out of range")
    return value


def _state(value):
    if not isinstance(value, Mapping):
        raise ValueError("state must be a mapping")
    return asdict(parse_state(dict(value)))


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object field")
        result[key] = value
    return result


def _invalid_constant(_value):
    raise ValueError("nonfinite JSON value")


def _origin(url, allow_loopback_http):
    if not isinstance(url, str) or not url.isascii() or any(ord(c) < 33 or ord(c) == 127 for c in url):
        raise ValueError("use an ASCII controller origin without whitespace")
    parsed = urlsplit(url)
    if (not parsed.hostname or parsed.username is not None or parsed.password is not None
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise ValueError("use a controller origin without credentials, path, query, or fragment")
    if parsed.scheme == "https":
        return parsed.hostname, parsed.port or 443, True
    if parsed.scheme == "http" and allow_loopback_http:
        try:
            address = ipaddress.ip_address(parsed.hostname)
        except ValueError:
            address = None
        if address is not None and address.is_loopback:
            return parsed.hostname, parsed.port or 80, False
    raise ValueError("HTTPS is required outside explicit IP-loopback development")


def _private_file(path):
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid():
        os.close(fd)
        raise OSError("agent journal and lock must be private regular files owned by the agent")
    return fd


class _Journal:
    """A bounded journal with a permanent high-water mark for one node."""

    def __init__(self, path, node_id):
        self.path = Path(path).absolute()
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.node_id = node_id

    @contextmanager
    def locked(self):
        fd = _private_file(self.lock_path)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise _JournalBusy from exc
            yield
        finally:
            os.close(fd)

    @contextmanager
    def open(self):
        os.close(_private_file(self.path))
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=1)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA trusted_schema=OFF")
            app = db.execute("PRAGMA application_id").fetchone()[0]
            version = db.execute("PRAGMA user_version").fetchone()[0]
            populated = db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone() is not None
            if (app, version) not in ((0, 0), (_JOURNAL_ID, 1)) or (app == 0 and populated):
                raise OSError("incompatible agent journal")
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise OSError("unable to enable WAL for the agent journal")
            db.execute("PRAGMA synchronous=FULL")
            if app == 0:
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute("CREATE TABLE owner (id TEXT PRIMARY KEY)")
                    db.execute("INSERT INTO owner VALUES (?)", (self.node_id,))
                    db.execute("""CREATE TABLE latest_round (
                        singleton INTEGER PRIMARY KEY CHECK(singleton=1), epoch INTEGER NOT NULL,
                        request_hash TEXT NOT NULL, decision_id TEXT NOT NULL, budget INTEGER NOT NULL,
                        stage TEXT NOT NULL, feedback TEXT, learned INTEGER
                    )""")
                    db.execute(f"PRAGMA application_id={_JOURNAL_ID}")
                    db.execute("PRAGMA user_version=1")
            owners = db.execute("SELECT id FROM owner").fetchall()
            if len(owners) != 1 or owners[0][0] != self.node_id:
                raise OSError("agent journal belongs to a different node")
            yield db


class MaintenanceAgent:
    """Execute optional work at most once per epoch using a durable local journal."""

    def __init__(self, controller_url, node_id, token, journal_path, *, max_budget=4,
                 timeout=3.0, allow_loopback_http=False):
        if not isinstance(node_id, str) or NODE_ID.fullmatch(node_id) is None:
            raise ValueError("invalid node ID")
        if not isinstance(token, str) or _TOKEN.fullmatch(token) is None:
            raise ValueError("invalid node token")
        if type(timeout) not in (int, float) or not 0.1 <= timeout <= 15:
            raise ValueError("timeout must be 0.1 to 15 seconds")
        self.node_id = node_id
        self._token = token
        self.max_budget = _check_int(max_budget, 4)
        self.timeout = timeout
        self._host, self._port, self._tls = _origin(controller_url, allow_loopback_http)
        self._journal = _Journal(journal_path, node_id)

    def _post(self, route, payload):
        if self._tls:
            connection = HTTPSConnection(self._host, self._port, timeout=self.timeout,
                                         context=ssl.create_default_context())
        else:
            connection = HTTPConnection(self._host, self._port, timeout=self.timeout)
        try:
            connection.request("POST", route, body=_json(payload).encode("utf-8"), headers={
                "Authorization": f"Bearer {self._token}", "X-Node-ID": self.node_id,
                "Content-Type": "application/json", "Accept": "application/json",
            })
            with connection.getresponse() as response:
                if response.status not in (200, 201):
                    raise _ControllerError(response.status)
                if response.getheader("Content-Type", "").partition(";")[0].strip().lower() != "application/json":
                    raise _ControllerError()
                raw = response.read(_MAX_RESPONSE + 1)
                if len(raw) > _MAX_RESPONSE:
                    raise _ControllerError()
                return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                                  parse_constant=_invalid_constant)
        except (OSError, HTTPException, ValueError, RecursionError) as exc:
            raise _ControllerError() from exc
        finally:
            connection.close()

    def _lease(self, payload, cap):
        reply = self._post("/v1/leases", payload)
        fields = {"schema_version", "decision_id", "node_id", "epoch", "expires_at", "budget", "source"}
        if not isinstance(reply, dict) or reply.keys() != fields:
            raise ValueError("invalid lease response")
        decision = reply["decision_id"]
        if (type(reply["schema_version"]) is not int or reply["schema_version"] != 1
                or reply["node_id"] != self.node_id
                or _check_int(reply["epoch"], MAX_EPOCH, 1) != payload["epoch"]
                or not isinstance(decision, str) or DECISION_ID.fullmatch(decision) is None
                or _check_int(reply["budget"], 4) not in BUDGETS or reply["source"] not in _SOURCES):
            raise ValueError("invalid lease response")
        return ExecutionLease(decision, payload["epoch"], min(cap, reply["budget"]),
                              _check_int(reply["expires_at"], MAX_EPOCH, 1))

    def _acknowledge(self, db, row):
        epoch, decision, budget = row["epoch"], row["decision_id"], row["budget"]
        try:
            reply = self._post("/v1/feedback", json.loads(row["feedback"]))
        except _ControllerError as exc:
            if exc.status not in (404, 409, 410, 422):
                return RoundResult("feedback_pending", epoch, decision, budget)
            with db:
                db.execute("UPDATE latest_round SET stage='rejected' WHERE epoch=?", (epoch,))
            return RoundResult("feedback_rejected", epoch, decision, budget)
        fields = {"schema_version", "decision_id", "recorded", "learned"}
        if (not isinstance(reply, dict) or reply.keys() != fields or type(reply["schema_version"]) is not int
                or reply["schema_version"] != 1 or reply["decision_id"] != decision
                or reply["recorded"] is not True or type(reply["learned"]) is not bool):
            return RoundResult("feedback_pending", epoch, decision, budget)
        with db:
            db.execute("UPDATE latest_round SET stage='recorded', learned=? WHERE epoch=?",
                       (reply["learned"], epoch))
        return RoundResult("recorded", epoch, decision, budget, reply["learned"])

    def _previous(self, db, row, epoch, request_hash):
        if epoch < row["epoch"]:
            return RoundResult("stale_epoch", epoch)
        if epoch == row["epoch"] and row["request_hash"] != request_hash:
            return RoundResult("conflict", epoch)
        if row["stage"] == "pending":
            outcome = self._acknowledge(db, row)
            if epoch == row["epoch"] or outcome.status == "feedback_pending":
                return outcome
        if epoch == row["epoch"]:
            statuses = {"reserved": "execution_uncertain", "recorded": "recorded",
                        "rejected": "feedback_rejected", "expired": "expired"}
            learned = None if row["learned"] is None else bool(row["learned"])
            return RoundResult(statuses[row["stage"]], epoch, row["decision_id"], row["budget"], learned)
        return None

    def _run(self, db, payload, request_hash, execute):
        epoch = payload["epoch"]
        row = db.execute("SELECT * FROM latest_round WHERE singleton=1").fetchone()
        if row is not None:
            previous = self._previous(db, row, epoch, request_hash)
            if previous is not None:
                return previous
        state = payload["state"]
        cap = min(state["pending"], state["headroom"], self.max_budget)
        try:
            lease = self._lease(payload, cap)
        except _ControllerError as exc:
            return RoundResult("conflict" if exc.status == 409 else "controller_unavailable", epoch)
        except ValueError:
            return RoundResult("invalid_lease", epoch)
        if lease.expires_at <= time.time():
            return RoundResult("expired", epoch, lease.decision_id)
        with db:
            db.execute("REPLACE INTO latest_round VALUES (1, ?, ?, ?, ?, 'reserved', NULL, NULL)",
                       (epoch, request_hash, lease.decision_id, lease.budget))
        # A crash after committing the reservation leaves an uncertain action; retries cannot reapply it.
        if lease.expires_at <= time.time():
            with db:
                db.execute("UPDATE latest_round SET stage='expired', budget=0 WHERE epoch=?", (epoch,))
            return RoundResult("expired", epoch, lease.decision_id)
        try:
            outcome = execute(lease)
            if not isinstance(outcome, MaintenanceOutcome):
                raise ValueError("executor must return MaintenanceOutcome")
            applied = _check_int(outcome.applied_budget, lease.budget)
            feedback = {
                "schema_version": 1, "decision_id": lease.decision_id, "applied_budget": applied,
                "successful_repairs": _check_int(outcome.successful_repairs, applied),
                "control_messages": _check_int(outcome.control_messages, MAX_COUNTER),
                "next_state": _state(outcome.next_state),
            }
        except Exception:
            return RoundResult("execution_uncertain", epoch, lease.decision_id, lease.budget)
        with db:
            db.execute("UPDATE latest_round SET stage='pending', feedback=? WHERE epoch=?", (_json(feedback), epoch))
        return self._acknowledge(db, db.execute("SELECT * FROM latest_round WHERE singleton=1").fetchone())

    def run_round(self, epoch: int, snapshot: Mapping[str, int],
                  execute: Callable[[ExecutionLease], MaintenanceOutcome]) -> RoundResult:
        """Call the optional worker with a locally capped lease; record observed feedback."""
        payload = {"schema_version": 1, "epoch": _check_int(epoch, MAX_EPOCH, 1), "state": _state(snapshot)}
        if not callable(execute):
            raise ValueError("execute must be callable")
        request_hash = sha256(_json(payload).encode("utf-8")).hexdigest()
        try:
            with self._journal.locked(), self._journal.open() as db:
                return self._run(db, payload, request_hash, execute)
        except _JournalBusy:
            return RoundResult("busy", epoch)
        except (OSError, sqlite3.Error):
            return RoundResult("journal_unavailable", epoch)
