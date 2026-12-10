"""ASGI transport for authenticated maintenance leases and feedback."""

import asyncio
from collections import Counter
from collections.abc import Mapping
from hashlib import sha256
from hmac import compare_digest
import json
import logging
import math
import os
from pathlib import Path
import re
import stat
from types import MappingProxyType
from typing import NamedTuple
from uuid import uuid4

from peer_maintenance.store import Conflict, InvalidInput, Store, Unavailable


BODY_LIMIT = 16 * 1024
SECRET_FILE_LIMIT = 64 * 1024
MAX_NODES = 128
BODY_TIMEOUT = 5.0
MAX_INFLIGHT = 24
TOKEN = re.compile(rb"[A-Za-z0-9._~+/=-]{32,256}")
NODE_ID = re.compile(rb"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
UNKNOWN_DIGEST = bytes(32)
RETRY = ((b"retry-after", b"1"),)
WWW_AUTH = ((b"www-authenticate", b"Bearer"),)
ROUTES = {
    "/healthz": ("health", "GET"),
    "/readyz": ("readiness", "GET"),
    "/metrics": ("metrics", "GET"),
    "/v1/leases": ("lease", "POST"),
    "/v1/feedback": ("feedback", "POST"),
}
LEASE_SOURCES = ("baseline", "guardrail", "adaptive")
LOG = logging.getLogger("uvicorn.error")


class RequestError(Exception):
    def __init__(self, status, code, message, headers=()):
        super().__init__(message)
        self.status = status
        self.code = code
        self.headers = headers


class Disconnected(Exception):
    """The peer closed the connection before sending a complete request."""


class Response(NamedTuple):
    status: int
    body: bytes
    headers: tuple = ()
    content_type: bytes = b"application/json; charset=utf-8"


class SecretRegistry(NamedTuple):
    nodes: Mapping[str, bytes]
    metrics: bytes


def encode_json(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("ascii")


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate object key")
        obj[key] = value
    return obj


def bad_constant(_value):
    raise ValueError("nonfinite JSON number")


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite JSON number")
    return number


def parse_json(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object,
                      parse_float=finite_float, parse_constant=bad_constant)


def token_digest(token):
    if not isinstance(token, str) or not token.isascii():
        raise ValueError("Tokens must contain 32–256 URL-safe or base64 characters")
    raw = token.encode("ascii")
    if not TOKEN.fullmatch(raw):
        raise ValueError("Tokens must contain 32–256 URL-safe or base64 characters")
    return sha256(raw).digest()


def load_secrets(path):
    # Check the opened object, rather than a pre-open stat. Runtime secret mounts
    # can legitimately use symlinks. Nonblocking open avoids hanging on a FIFO.
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            metadata = os.fstat(stream.fileno())
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > SECRET_FILE_LIMIT:
                raise ValueError("Expected a small regular secrets file")
            raw = stream.read(SECRET_FILE_LIMIT + 1)
        if len(raw) > SECRET_FILE_LIMIT:
            raise ValueError("Secrets file exceeds the size limit")
        keys = parse_json(raw)
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError("PEER_RL_SECRETS_FILE must contain valid UTF-8 JSON in a bounded regular file") from exc
    if not isinstance(keys, dict) or set(keys) != {"nodes", "metrics_token"}:
        raise ValueError("Secrets file requires exactly nodes and metrics_token")
    if not isinstance(keys["nodes"], dict) or not 1 <= len(keys["nodes"]) <= MAX_NODES:
        raise ValueError(f"Secrets file requires 1–{MAX_NODES} node tokens")
    metrics = token_digest(keys["metrics_token"])
    seen = {metrics}
    nodes = {}
    for node, token in keys["nodes"].items():
        if not node.isascii() or not NODE_ID.fullmatch(node.encode("ascii")):
            raise ValueError("Secrets file contains an invalid node identifier")
        digest = token_digest(token)
        if digest in seen:
            raise ValueError("Each node and the metrics endpoint require distinct tokens")
        seen.add(digest)
        nodes[node] = digest
    return SecretRegistry(MappingProxyType(nodes), metrics)


def single_header(headers, name):
    values = [value for key, value in headers if key.lower() == name]
    if len(values) > 1:
        raise RequestError(400, "duplicate_header", "Repeated request headers are not supported")
    return values[0] if values else None


def request_digest(headers):
    credential = single_header(headers, b"authorization") or b""
    token = credential[7:]
    if credential[:7].lower() != b"bearer " or not TOKEN.fullmatch(token):
        raise RequestError(401, "unauthorized", "A valid bearer token is required", WWW_AUTH)
    return sha256(token).digest()


async def read_json(headers, receive):
    media = single_header(headers, b"content-type") or b""
    encoding = single_header(headers, b"content-encoding")
    if media.split(b";", 1)[0].strip().lower() != b"application/json" or encoding not in (None, b"identity"):
        raise RequestError(415, "unsupported_media_type", "Send uncompressed application/json")
    length = single_header(headers, b"content-length")
    if length is not None and not length.isdigit():
        raise RequestError(400, "invalid_content_length", "Invalid Content-Length")
    if length is not None and (len(length) > 8 or int(length) > BODY_LIMIT):
        raise RequestError(413, "body_too_large", "Body exceeds 16,384 bytes")
    body = bytearray()
    try:
        async with asyncio.timeout(BODY_TIMEOUT):
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    raise Disconnected
                chunk = message.get("body", b"")
                if len(body) + len(chunk) > BODY_LIMIT:
                    raise RequestError(413, "body_too_large", "Body exceeds 16,384 bytes")
                body.extend(chunk)
                if not message.get("more_body", False):
                    break
    except TimeoutError as exc:
        raise RequestError(408, "body_timeout", "Request body did not arrive in time") from exc
    if length is not None and len(body) != int(length):
        raise RequestError(400, "invalid_content_length", "Body length does not match Content-Length")
    try:
        return parse_json(body)
    except (ValueError, RecursionError) as exc:
        raise RequestError(400, "invalid_json", "Send valid UTF-8 JSON with unique keys") from exc


def integer_option(name, default, minimum, maximum):
    value = os.environ.get(name, str(default))
    if not value.isascii() or not value.isdigit() or len(value) > 9 or not minimum <= int(value) <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return int(value)


class MaintenanceAPI:
    def __init__(self, secrets, store, mode):
        self.secrets = secrets
        self.store = store
        self.mode = mode
        self.started = False
        self.inflight = 0
        self.requests = Counter()
        self.leases = Counter()
        self.feedbacks = Counter()

    async def lifespan(self, receive, send):
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                try:
                    await asyncio.to_thread(self.store.initialize)
                except (Unavailable, OSError, ValueError) as exc:
                    LOG.error("peer-maintenance startup failed (%s)", type(exc).__name__)
                    await send({"type": "lifespan.startup.failed", "message": "Peer maintenance startup failed"})
                    return
                self.started = True
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                self.started = False
                await send({"type": "lifespan.shutdown.complete"})
                return

    def require_node(self, headers):
        name = single_header(headers, b"x-node-id") or b""
        node = name.decode("ascii") if NODE_ID.fullmatch(name) else ""
        expected = self.secrets.nodes.get(node)
        matches = compare_digest(request_digest(headers), expected or UNKNOWN_DIGEST)
        if expected is None or not matches:
            raise RequestError(401, "unauthorized", "A valid node credential is required", WWW_AUTH)
        return node

    def metrics(self):
        lines = ["# TYPE peer_maintenance_http_requests_total counter"]
        lines.extend(f'peer_maintenance_http_requests_total{{route="{route}",status="{status}"}} {count}'
                     for (route, status), count in sorted(self.requests.items()))
        lines.append("# TYPE peer_maintenance_lease_responses_total counter")
        lines.extend(f'peer_maintenance_lease_responses_total{{source="{source}"}} {self.leases[source]}'
                     for source in LEASE_SOURCES)
        lines.append("# TYPE peer_maintenance_feedback_responses_total counter")
        lines.extend(f'peer_maintenance_feedback_responses_total{{learned="{learned}"}} {self.feedbacks[learned]}'
                     for learned in ("true", "false"))
        lines.extend(("# TYPE peer_maintenance_inflight_requests gauge", f"peer_maintenance_inflight_requests {self.inflight}"))
        return Response(200, ("\n".join(lines) + "\n").encode("ascii"),
                        content_type=b"text/plain; version=0.0.4; charset=utf-8")

    async def dispatch(self, scope, route, expected_method, receive):
        if route == "unmatched":
            raise RequestError(404, "not_found", "Endpoint does not exist")
        if scope["method"] != expected_method:
            raise RequestError(405, "method_not_allowed", "HTTP method is not supported",
                               ((b"allow", expected_method.encode("ascii")),))
        if scope.get("query_string"):
            raise RequestError(400, "unsupported_query", "Query parameters are not supported")
        if route == "health":
            return Response(200, encode_json({"status": "ok"}))
        headers = scope.get("headers", ())
        if route == "metrics":
            if not compare_digest(request_digest(headers), self.secrets.metrics):
                raise RequestError(401, "unauthorized", "A valid metrics credential is required", WWW_AUTH)
            return self.metrics()
        node = self.require_node(headers) if route != "readiness" else None
        if not self.started or self.inflight >= MAX_INFLIGHT:
            raise RequestError(503, "temporarily_unavailable", "Controller is temporarily unavailable", RETRY)

        self.inflight += 1
        try:
            if route == "readiness":
                if not await asyncio.to_thread(self.store.ready):
                    raise RequestError(503, "not_ready", "Controller is temporarily unavailable", RETRY)
                return Response(200, encode_json({"status": "ready", "mode": self.mode}))
            payload = await read_json(headers, receive)
            if route == "lease":
                result = await asyncio.to_thread(self.store.lease, node, payload)
                if result["source"] in LEASE_SOURCES:
                    self.leases[result["source"]] += 1
            else:
                result = await asyncio.to_thread(self.store.feedback, node, payload)
                self.feedbacks["true" if result["learned"] else "false"] += 1
            return Response(200, encode_json(result))
        except InvalidInput as exc:
            raise RequestError(422, "invalid_payload", "Payload does not match the maintenance contract") from exc
        except Conflict as exc:
            raise RequestError(409, "state_conflict", "Request conflicts with the recorded maintenance state") from exc
        except Unavailable as exc:
            raise RequestError(503, "storage_unavailable", "Controller storage is temporarily unavailable", RETRY) from exc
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
        route, expected_method = ROUTES.get(scope["path"], ("unmatched", None))
        try:
            response = await self.dispatch(scope, route, expected_method, receive)
        except Disconnected:
            self.requests[route, 499] += 1
            return
        except RequestError as exc:
            response = Response(exc.status, encode_json({
                "error": {"code": exc.code, "message": str(exc)}, "request_id": request_id,
            }), exc.headers)
        except Exception as exc:
            LOG.error("peer-maintenance request %s failed (%s)", request_id, type(exc).__name__)
            response = Response(500, encode_json({
                "error": {"code": "internal_error", "message": "Controller request failed"}, "request_id": request_id,
            }))
        self.requests[route, response.status] += 1
        if route in {"lease", "feedback"} or response.status >= 400:
            LOG.info(json.dumps({"event": "peer_maintenance_request", "route": route,
                                 "status": response.status, "request_id": request_id}, separators=(",", ":")))
        headers = [(b"content-type", response.content_type),
                   (b"content-length", str(len(response.body)).encode("ascii")),
                   (b"cache-control", b"no-store"), (b"x-content-type-options", b"nosniff"),
                   (b"x-request-id", request_id.encode("ascii")), *response.headers]
        await send({"type": "http.response.start", "status": response.status, "headers": headers})
        await send({"type": "http.response.body", "body": response.body})


def create_app():
    secret_path = os.environ.get("PEER_RL_SECRETS_FILE")
    if not secret_path:
        raise ValueError("PEER_RL_SECRETS_FILE is required")
    mode = os.environ.get("PEER_RL_MODE", "baseline")
    if mode not in {"baseline", "adaptive"}:
        raise ValueError("PEER_RL_MODE must be baseline or adaptive")
    ttl = integer_option("PEER_RL_TTL_SECONDS", 30, 1, 300)
    retention = integer_option("PEER_RL_RETENTION_SECONDS", 86_400, ttl, 604_800)
    secrets = load_secrets(secret_path)
    store = Store(Path(os.environ.get("PEER_RL_DB", "peer-maintenance.sqlite3")), mode=mode,
                  max_budget=integer_option("PEER_RL_MAX_BUDGET", 4, 0, 4),
                  ttl_seconds=ttl, retention_seconds=retention,
                  max_rows=integer_option("PEER_RL_MAX_ROWS", 10_000, 1, 100_000))
    return MaintenanceAPI(secrets, store, mode)
