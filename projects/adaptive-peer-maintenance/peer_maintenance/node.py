"""TLS peer runtime for an explicitly enrolled maintenance overlay."""

import asyncio
from collections import Counter
from dataclasses import asdict, dataclass
import fcntl
from hmac import compare_digest
from http.client import HTTPException, HTTPSConnection
import ipaddress
import logging
import os
from pathlib import Path
import re
import socket
import ssl
import stat
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

from .agent import MaintenanceAgent, MaintenanceOutcome
from .api import (
    Disconnected, RequestError, Response, RETRY, WWW_AUTH, encode_json,
    parse_json, read_json, request_digest, single_header, token_digest,
)
from .overlay_store import (
    MAX_HOPS, OverlayConflict, OverlayInvalid, OverlayStore, OverlayUnavailable,
)
from .schema import DECISION_ID, InvalidInput, validate_node_id


LOG = logging.getLogger("uvicorn.error")
MAX_PEERS = 16
MAX_CONFIG_BYTES = 64 * 1024
MAX_REPLY = 8 * 1024
MAX_INFLIGHT = 24
PEER_TIMEOUT = 2.0
OUTBOX_INTERVAL = 0.25
HOST = re.compile(r"[A-Za-z0-9.-]{1,253}")
ROUTES = {
    "/healthz": ("health", "GET"),
    "/readyz": ("ready", "GET"),
    "/v1/events": ("submit", "POST"),
    "/v1/node": ("status", "GET"),
    "/v1/peer-health": ("peer-health", "GET"),
    "/v1/peer-events": ("peer-event", "POST"),
}
EVENT_PREFIX = "/v1/events/"


@dataclass(frozen=True)
class Peer:
    id: str
    host: str
    port: int
    inbound_digest: bytes
    outbound_token: str


@dataclass(frozen=True)
class Config:
    node_id: str
    controller_url: str
    controller_token: str
    operator_digest: bytes
    peers: tuple[Peer, ...]
    ca_file: str
    target_degree: int
    min_degree: int
    interval_seconds: int


def fields(payload, names):
    if not isinstance(payload, dict) or payload.keys() != set(names.split()):
        raise ValueError("Unexpected or missing fields")


def integer(value, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError("Integer field is out of range")
    return value


def origin(value):
    if not isinstance(value, str) or not value.isascii() or any(ord(c) <= 32 or ord(c) == 127 for c in value):
        raise ValueError("Expected an ASCII HTTPS origin")
    parsed = urlsplit(value)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise ValueError("Expected an HTTPS origin without credentials, path, query, or fragment")
    try:
        ipaddress.ip_address(parsed.hostname)
    except ValueError:
        if not HOST.fullmatch(parsed.hostname):
            raise ValueError("Invalid destination hostname") from None
    return parsed.hostname, integer(parsed.port if parsed.port is not None else 443, 1, 65535)


def load_config(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_CONFIG_BYTES:
                raise ValueError("Expected a bounded regular node configuration")
            raw = handle.read(MAX_CONFIG_BYTES + 1)
        if len(raw) > MAX_CONFIG_BYTES:
            raise ValueError("Node configuration exceeds its size limit")
        value = parse_json(raw)
        fields(value, "node_id controller_url controller_token operator_token peers ca_file target_degree min_degree interval_seconds")
        node_id = validate_node_id(value["node_id"])
        origins = {origin(value["controller_url"])}
        operator = token_digest(value["operator_token"])
        controller = token_digest(value["controller_token"])
        if compare_digest(operator, controller):
            raise ValueError("Node credentials must have distinct scopes")
        digests = {operator, controller}
        ids = {node_id}
        peers = []
        if not isinstance(value["peers"], list) or len(value["peers"]) > MAX_PEERS:
            raise ValueError("Invalid peer count")
        for item in value["peers"]:
            fields(item, "id url inbound_token outbound_token")
            peer_id = validate_node_id(item["id"])
            destination = origin(item["url"])
            inbound = token_digest(item["inbound_token"])
            outbound = token_digest(item["outbound_token"])
            if (peer_id in ids or destination in origins or inbound in digests or outbound in digests
                    or compare_digest(inbound, outbound)):
                raise ValueError("Identifiers, origins, and credentials must be unique")
            peers.append(Peer(peer_id, *destination, inbound, item["outbound_token"]))
            ids.add(peer_id)
            origins.add(destination)
            digests.update((inbound, outbound))
        degree = integer(value["target_degree"], bool(peers), len(peers))
        minimum = integer(value["min_degree"], bool(peers), degree)
        ca_file = value["ca_file"]
        if not isinstance(ca_file, str) or not os.path.isabs(ca_file):
            raise ValueError("ca_file must be an absolute file path")
        return Config(node_id, value["controller_url"], value["controller_token"], operator,
                      tuple(peers), ca_file, degree, minimum, integer(value["interval_seconds"], 1, 300))
    except (OSError, ValueError, RecursionError):
        raise ValueError("Invalid PEER_RL_NODE_CONFIG. Check the bounded JSON config and credential scopes.") from None


def acquire_runtime_lock(path):
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid():
            raise OSError("Node lock must be a private regular file owned by the service")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise


class OverlayNode:
    def __init__(self, config, store, agent, tls):
        self.config = config
        self.store = store
        self.agent = agent
        self.tls = tls
        self.peers = {peer.id: peer for peer in config.peers}
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.shutdown = asyncio.Event()
        self.tasks = ()
        self.active = set()
        self.last_round = None
        self.stats = Counter()
        self.inflight = 0
        self.started = False
        self.round_cursor = 0

    def destinations(self, excluded=None):
        with self.lock:
            choices = self.active or self.peers.keys()
            return tuple(peer for peer in sorted(choices) if peer != excluded)

    def telemetry(self):
        with self.lock:
            return {
                "schema_version": 1, "node_id": self.config.node_id,
                "active_peers": sorted(self.active), "min_degree": self.config.min_degree,
                "target_degree": self.config.target_degree, "last_round": self.last_round,
                "optional_repairs_total": self.stats["optional_repaired"],
                "learned_optional_repairs_total": self.stats["learned_optional_repaired"],
                "learned_feedback_total": self.stats["learned_feedback"],
                "forwarded_total": self.stats["forwarded"],
                "forwarding_retries_total": self.stats["retry"],
                "forwarding_retired_total": self.stats["retired"],
                "maintenance_errors_total": self.stats["maintenance_errors"],
            }

    def exchange(self, peer, route, payload=None, *, timeout=PEER_TIMEOUT):
        # Every destination, credential, and path is enrolled configuration.
        # http.client validates the certificate hostname and does not follow redirects.
        conn = HTTPSConnection(peer.host, peer.port, timeout=timeout, context=self.tls)
        sent = False
        timer = None
        try:
            deadline = time.monotonic() + timeout
            conn.connect()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None, sent
            transport = conn.sock
            transport.settimeout(remaining)

            def interrupt_read():
                try:
                    transport.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

            timer = threading.Timer(remaining, interrupt_read)
            timer.daemon = True
            timer.start()
            headers = {"Authorization": f"Bearer {peer.outbound_token}",
                       "X-Node-ID": self.config.node_id, "Accept": "application/json"}
            if payload is not None:
                headers["Content-Type"] = "application/json"
            conn.request("GET" if payload is None else "POST", route,
                         None if payload is None else encode_json(payload), headers)
            sent = True
            with conn.getresponse() as response:
                if (response.status != 200
                        or response.getheader("Content-Type", "").partition(";")[0].strip().lower() != "application/json"):
                    return None, sent
                raw = response.read(MAX_REPLY + 1)
                if len(raw) > MAX_REPLY:
                    return None, sent
                return parse_json(raw), sent
        except (OSError, ValueError, HTTPException, RecursionError):
            return None, sent
        finally:
            if timer is not None:
                timer.cancel()
            conn.close()

    def probe(self, peer_id, *, timeout=PEER_TIMEOUT):
        reply, transmitted = self.exchange(self.peers[peer_id], "/v1/peer-health", timeout=timeout)
        trusted = (isinstance(reply, dict) and type(reply.get("schema_version")) is int
                   and reply.get("schema_version") == 1 and reply.get("node_id") == peer_id
                   and reply.get("status") == "ok")
        with self.lock:
            if trusted:
                self.active.add(peer_id)
            else:
                self.active.discard(peer_id)
        return trusted, transmitted

    def maintenance(self):
        with self.lock:
            previous = sorted(self.active)
        attempted = set(previous)
        lost = 0
        for peer_id in previous:
            if self.stopping.is_set():
                return
            alive, _ = self.probe(peer_id)
            lost += int(not alive)
        known = sorted(self.peers)
        if known:
            pivot = self.round_cursor % len(known)
            known = known[pivot:] + known[:pivot]
            self.round_cursor += 1
        for peer_id in known:
            if self.stopping.is_set():
                return
            with self.lock:
                at_floor = len(self.active) >= self.config.min_degree
            if at_floor:
                break
            if peer_id not in attempted:
                self.probe(peer_id)
                attempted.add(peer_id)
        candidates = [peer for peer in known if peer not in attempted]
        with self.lock:
            neighbors = len(self.active)
        state = {"neighbors": neighbors, "lost": lost,
                 "pending": max(0, self.config.target_degree - neighbors), "headroom": len(candidates)}
        applied = 0
        repaired = 0
        messages = 0

        def execute(lease):
            nonlocal applied, repaired, messages
            for peer_id in candidates[:lease.budget]:
                remaining = lease.expires_at - time.time()
                if self.stopping.is_set() or remaining <= 0.05:
                    break
                alive, transmitted = self.probe(peer_id, timeout=min(PEER_TIMEOUT, remaining))
                applied += 1
                repaired += int(alive)
                messages += int(transmitted)
            after = neighbors + repaired
            return MaintenanceOutcome(applied, repaired, messages, {
                "neighbors": after, "lost": lost, "pending": max(0, self.config.target_degree - after),
                "headroom": len(candidates) - applied,
            })

        result = self.agent.run_round(self.store.next_epoch(), state, execute)
        with self.lock:
            self.last_round = {**asdict(result), "applied_budget": applied,
                               "successful_repairs": repaired, "control_messages": messages}
            self.stats["optional_repaired"] += repaired
            if result.learned:
                self.stats["learned_feedback"] += 1
                # The feedback may be an acknowledgment for a prior round.
                if result.status == "recorded" and applied > 0:
                    self.stats["learned_optional_repaired"] += repaired

    def drain(self):
        for delivery in self.store.due(4):
            if self.stopping.is_set():
                return
            peer_id, message_id = delivery["peer_id"], delivery["message_id"]
            with self.lock:
                active = peer_id in self.active
            reply = None
            if active and peer_id in self.peers:
                payload = {key: delivery[key] for key in ("message_id", "message", "hops")}
                reply, _ = self.exchange(self.peers[peer_id], "/v1/peer-events", payload)
            if (isinstance(reply, dict) and type(reply.get("schema_version")) is int
                    and reply.get("schema_version") == 1 and reply.get("message_id") == message_id
                    and type(reply.get("recorded")) is bool):
                count = self.store.sent(message_id, peer_id)
                if count:
                    with self.lock:
                        self.stats["forwarded"] += 1
            else:
                queued = self.store.retry(message_id, peer_id)
                with self.lock:
                    self.stats["retry" if queued else "retired"] += 1

    async def background(self, name, work, interval):
        while not self.stopping.is_set():
            try:
                await asyncio.to_thread(work)
            except (OverlayUnavailable, OSError, ValueError) as exc:
                with self.lock:
                    self.stats["maintenance_errors"] += 1
                LOG.warning("overlay background %s failed (%s)", name, type(exc).__name__)
            try:
                await asyncio.wait_for(self.shutdown.wait(), timeout=interval)
            except TimeoutError:
                continue

    async def lifespan(self, receive, send):
        lock = None
        message = {}
        try:
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    try:
                        lock = acquire_runtime_lock(self.store.path.with_name(self.store.path.name + ".node.lock"))
                        await asyncio.to_thread(self.store.initialize)
                    except (OverlayUnavailable, OSError, ValueError) as exc:
                        LOG.error("overlay startup failed (%s)", type(exc).__name__)
                        await send({"type": "lifespan.startup.failed", "message": "Overlay startup failed"})
                        return
                    self.tasks = (
                        asyncio.create_task(self.background("maintenance", self.maintenance, self.config.interval_seconds)),
                        asyncio.create_task(self.background("outbox", self.drain, OUTBOX_INTERVAL)),
                    )
                    self.started = True
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    return
        finally:
            self.started = False
            self.stopping.set()
            self.shutdown.set()
            # Workers check stopping between network calls. Wait for the current
            # operations before releasing the single-drainer lock.
            if self.tasks:
                await asyncio.gather(*self.tasks, return_exceptions=True)
            if lock is not None:
                os.close(lock)
            if message.get("type") == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})

    def authenticate(self, headers, *, peer):
        presented = request_digest(headers)
        if peer:
            raw_id = single_header(headers, b"x-node-id") or b""
            enrolled = self.peers.get(raw_id.decode("ascii", errors="replace"))
            expected = enrolled.inbound_digest if enrolled else bytes(32)
            if not compare_digest(presented, expected) or enrolled is None:
                raise RequestError(401, "unauthorized", "A valid peer credential is required", WWW_AUTH)
            return enrolled.id
        if not compare_digest(presented, self.config.operator_digest):
            raise RequestError(401, "unauthorized", "A valid operator credential is required", WWW_AUTH)
        return None

    async def dispatch(self, scope, route, method, message_id, receive):
        if route is None:
            raise RequestError(404, "not_found", "Endpoint does not exist")
        if scope["method"] != method:
            raise RequestError(405, "method_not_allowed", "HTTP method is not supported",
                               ((b"allow", method.encode("ascii")),))
        if scope.get("query_string"):
            raise RequestError(400, "unsupported_query", "Query parameters are not supported")
        if route == "health":
            return Response(200, encode_json({"status": "ok"}))
        headers = scope.get("headers", ())
        sender = self.authenticate(headers, peer=route.startswith("peer-")) if route != "ready" else None
        if not self.started or self.inflight >= MAX_INFLIGHT:
            raise RequestError(503, "temporarily_unavailable", "Node is temporarily unavailable", RETRY)
        if route == "peer-health":
            return Response(200, encode_json({"schema_version": 1, "node_id": self.config.node_id, "status": "ok"}))
        if route == "status":
            return Response(200, encode_json(self.telemetry()))
        self.inflight += 1
        try:
            if route == "ready":
                if any(task.done() for task in self.tasks) or not await asyncio.to_thread(self.store.ready):
                    raise RequestError(503, "not_ready", "Node is temporarily unavailable", RETRY)
                return Response(200, encode_json({"status": "ready"}))
            if route == "lookup":
                event = await asyncio.to_thread(self.store.lookup, message_id)
                if event is None:
                    raise RequestError(404, "not_found", "Event is unavailable")
                return Response(200, encode_json({"schema_version": 1, **event}))
            payload = await read_json(headers, receive)
            if route == "submit":
                fields(payload, "message")
                key = single_header(headers, b"idempotency-key")
                if key is not None:
                    message_id = key.decode("ascii", errors="replace")
                    if not DECISION_ID.fullmatch(message_id):
                        raise OverlayInvalid("Invalid event idempotency key")
                else:
                    message_id = str(uuid4())
                await asyncio.to_thread(self.store.record, message_id, payload["message"], MAX_HOPS,
                                        self.destinations())
                return Response(202, encode_json({"schema_version": 1, "message_id": message_id, "accepted": True}))
            fields(payload, "message_id message hops")
            recorded = await asyncio.to_thread(self.store.record, payload["message_id"], payload["message"],
                                               payload["hops"], self.destinations(excluded=sender))
            return Response(200, encode_json({"schema_version": 1, "message_id": payload["message_id"],
                                              "recorded": recorded}))
        except ValueError as exc:
            raise RequestError(422, "invalid_payload", "Payload does not match the event contract") from exc
        except OverlayConflict as exc:
            raise RequestError(409, "event_conflict", "Event identifier is bound to different content") from exc
        except OverlayUnavailable as exc:
            raise RequestError(503, "storage_unavailable", "Node storage is temporarily unavailable", RETRY) from exc
        finally:
            self.inflight -= 1

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            await self.lifespan(receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        request_id = str(uuid4())
        path = scope["path"]
        route, method = ROUTES.get(path, (None, None))
        message_id = path.removeprefix(EVENT_PREFIX) if path.startswith(EVENT_PREFIX) else ""
        if DECISION_ID.fullmatch(message_id):
            route, method = "lookup", "GET"
        try:
            response = await self.dispatch(scope, route, method, message_id, receive)
        except Disconnected:
            return
        except RequestError as exc:
            response = Response(exc.status, encode_json({"request_id": request_id,
                "error": {"code": exc.code, "message": str(exc)}}), exc.headers)
        except Exception as exc:
            LOG.error("overlay request %s failed (%s)", request_id, type(exc).__name__)
            response = Response(500, encode_json({"request_id": request_id,
                "error": {"code": "internal_error", "message": "Node request failed"}}))
        headers = [(b"content-type", response.content_type),
                   (b"content-length", str(len(response.body)).encode("ascii")),
                   (b"cache-control", b"no-store"), (b"x-content-type-options", b"nosniff"),
                   (b"x-request-id", request_id.encode("ascii")), *response.headers]
        await send({"type": "http.response.start", "status": response.status, "headers": headers})
        await send({"type": "http.response.body", "body": response.body})


def create_app():
    source = os.environ.get("PEER_RL_NODE_CONFIG")
    if not source:
        raise ValueError("PEER_RL_NODE_CONFIG is required")
    config = load_config(source)
    events_db = Path(os.environ.get("PEER_RL_NODE_DB", "peer-maintenance-node.sqlite3")).resolve()
    agent_db = Path(os.environ.get("PEER_RL_AGENT_DB", "peer-maintenance-agent.sqlite3")).resolve()
    if events_db == agent_db:
        raise ValueError("The overlay store and maintenance journal require distinct paths")
    store = OverlayStore(events_db)
    agent = MaintenanceAgent(config.controller_url, config.node_id, config.controller_token,
                             agent_db)
    tls = ssl.create_default_context(cafile=config.ca_file)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    return OverlayNode(config, store, agent, tls)
