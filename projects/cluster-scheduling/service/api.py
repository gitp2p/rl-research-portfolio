"""ASGI boundary for authenticated, retry-safe scheduling recommendations."""

import asyncio
from collections import Counter
from hashlib import sha256
from hmac import compare_digest
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import NamedTuple
from uuid import uuid4

from service.policy import PolicyEngine, SnapshotError
from service.storage import IdempotencyConflict, Ledger, LedgerUnavailable


BODY_LIMIT = 65_536
BODY_TIMEOUT = 5.0
MAX_INFLIGHT = 24
TOKEN = re.compile(rb"[A-Za-z0-9._~+/=-]{32,256}")
KEY = re.compile(rb"[A-Za-z0-9._~-]{1,128}")
MODEL_DEFAULT = Path(__file__).with_name("model.json")
ROUTES = {
    "/healthz": ("health", "GET"),
    "/readyz": ("readiness", "GET"),
    "/metrics": ("metrics", "GET"),
    "/v1/decisions": ("decision", "POST"),
}
RETRY = ((b"retry-after", b"1"),)
LOG = logging.getLogger("uvicorn.error")


class RequestError(Exception):
    def __init__(self, status, code, message, headers=()):
        super().__init__(message)
        self.status = status
        self.code = code
        self.headers = headers


class Disconnected(Exception):
    """The peer closed the request before sending the complete body."""


class Response(NamedTuple):
    status: int
    body: bytes
    headers: tuple = ()
    content_type: bytes = b"application/json; charset=utf-8"


def encode_json(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("ascii")


def single_header(headers, name):
    values = [value for key, value in headers if key.lower() == name]
    if len(values) > 1:
        raise RequestError(400, "duplicate_header", "Repeated request headers are not supported")
    return values[0] if values else None


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON object key")
        obj[key] = value
    return obj


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite JSON number")
    return number


def bad_constant(_value):
    raise ValueError("nonfinite JSON constant")


async def read_json(headers, receive):
    content_type = single_header(headers, b"content-type")
    content_encoding = single_header(headers, b"content-encoding")
    if (content_type is None or content_type.split(b";", 1)[0].strip().lower() != b"application/json"
            or content_encoding not in (None, b"identity")):
        raise RequestError(415, "unsupported_media_type", "Send uncompressed application/json")
    content_length = single_header(headers, b"content-length")
    if content_length is not None:
        if not content_length.isdigit():
            raise RequestError(400, "invalid_content_length", "Invalid Content-Length")
        if len(content_length) > 10 or int(content_length) > BODY_LIMIT:
            raise RequestError(413, "body_too_large", "Body exceeds 65,536 bytes")

    raw = bytearray()
    try:
        async with asyncio.timeout(BODY_TIMEOUT):
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    raise Disconnected
                chunk = message.get("body", b"")
                if len(raw) + len(chunk) > BODY_LIMIT:
                    raise RequestError(413, "body_too_large", "Body exceeds 65,536 bytes")
                raw.extend(chunk)
                if not message.get("more_body", False):
                    break
    except TimeoutError as exc:
        raise RequestError(408, "body_timeout", "Request body did not arrive in time") from exc
    if content_length is not None and len(raw) != int(content_length):
        raise RequestError(400, "invalid_content_length", "Body length does not match Content-Length")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object,
                          parse_float=finite_float, parse_constant=bad_constant)
    except (ValueError, RecursionError) as exc:
        raise RequestError(400, "invalid_json", "Send valid UTF-8 JSON with unique keys") from exc


def bearer_from_environment():
    direct = os.environ.get("SCHEDULER_TOKEN")
    secret_file = os.environ.get("SCHEDULER_TOKEN_FILE")
    if (direct is None) == (secret_file is None):
        raise ValueError("Set exactly one of SCHEDULER_TOKEN and SCHEDULER_TOKEN_FILE")
    try:
        if secret_file is not None:
            with open(secret_file, "rb") as file:
                secret = file.read(259).removesuffix(b"\n").removesuffix(b"\r")
        else:
            secret = direct.encode("ascii")
    except (OSError, UnicodeError) as exc:
        raise ValueError("Unable to read scheduler bearer secret") from exc
    if not TOKEN.fullmatch(secret):
        raise ValueError("Scheduler bearer secret must contain 32–256 URL-safe or base64 characters")
    return secret


def integer_option(name, default, minimum, maximum):
    value = os.environ.get(name, str(default))
    if not value.isascii() or not value.isdigit() or len(value) > 9 or not minimum <= int(value) <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return int(value)


class SchedulerAPI:
    def __init__(self, secret, ledger, model_path):
        self.secret = secret
        self.ledger = ledger
        self.model_path = model_path
        self.engine = None
        self.inflight = 0
        self.requests = Counter()
        self.decisions = Counter()
        self.shadow = Counter()

    async def lifespan(self, receive, send):
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                try:
                    await asyncio.to_thread(self.ledger.initialize)
                    self.engine = await asyncio.to_thread(PolicyEngine, self.model_path)
                except (LedgerUnavailable, OSError, ValueError) as exc:
                    LOG.error("scheduler startup failed (%s)", type(exc).__name__)
                    await send({"type": "lifespan.startup.failed", "message": "Scheduler startup failed"})
                    return
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                self.engine = None
                await send({"type": "lifespan.shutdown.complete"})
                return

    def require_auth(self, headers):
        presented = single_header(headers, b"authorization") or b""
        if presented[:7].lower() != b"bearer " or not compare_digest(presented[7:], self.secret):
            raise RequestError(401, "unauthorized", "A valid bearer token is required",
                               ((b"www-authenticate", b"Bearer"),))

    def telemetry(self):
        lines = ["# TYPE scheduler_http_requests_total counter"]
        lines.extend(f'scheduler_http_requests_total{{route="{route}",status="{status}"}} {count}'
                     for (route, status), count in sorted(self.requests.items()))
        lines.append("# TYPE scheduler_decisions_total counter")
        lines.extend(f'scheduler_decisions_total{{outcome="{outcome}"}} {self.decisions[outcome]}'
                     for outcome in ("recorded", "replayed", "conflict", "unavailable"))
        lines.append("# TYPE scheduler_shadow_decisions_total counter")
        lines.extend(f'scheduler_shadow_decisions_total{{outcome="{outcome}"}} {self.shadow[outcome]}'
                     for outcome in ("match", "mismatch", "disabled", "unavailable", "incompatible"))
        lines.extend(("# TYPE scheduler_inflight_decisions gauge", f"scheduler_inflight_decisions {self.inflight}"))
        return Response(200, ("\n".join(lines) + "\n").encode("ascii"),
                        content_type=b"text/plain; version=0.0.4; charset=utf-8")

    async def decide(self, headers, receive):
        if self.engine is None or self.inflight >= MAX_INFLIGHT:
            self.decisions["unavailable"] += 1
            raise RequestError(503, "temporarily_unavailable", "Decision service is temporarily unavailable", RETRY)
        self.inflight += 1
        try:
            key = single_header(headers, b"idempotency-key") or b""
            if not KEY.fullmatch(key):
                raise RequestError(400, "invalid_idempotency_key", "Supply a valid Idempotency-Key")
            snapshot = await read_json(headers, receive)
            try:
                request_hash = sha256(encode_json(snapshot)).hexdigest()
            except (ValueError, RecursionError) as exc:
                raise RequestError(400, "invalid_json", "The JSON body cannot be canonicalized") from exc

            decision = None
            engine = self.engine

            def generate():
                nonlocal decision
                decision = engine.decide(snapshot)
                return encode_json({**decision, "schema_version": 1, "decision_id": str(uuid4())})

            try:
                body, replayed = await asyncio.to_thread(
                    self.ledger.resolve, sha256(key).hexdigest(), request_hash, generate,
                )
            except SnapshotError as exc:
                raise RequestError(422, "invalid_snapshot", str(exc)) from exc
            except IdempotencyConflict as exc:
                self.decisions["conflict"] += 1
                raise RequestError(409, "idempotency_conflict", "This key is tied to a different snapshot") from exc
            except LedgerUnavailable as exc:
                self.decisions["unavailable"] += 1
                raise RequestError(503, "ledger_unavailable", "Decision ledger is temporarily unavailable", RETRY) from exc

            self.decisions["replayed" if replayed else "recorded"] += 1
            if decision is not None:
                shadow = decision["shadow"]
                status = shadow["status"]
                if status == "scored":
                    status = "match" if shadow["matches_primary"] else "mismatch"
                self.shadow[status] += 1
            return Response(200, body, ((b"idempotency-replayed", b"true" if replayed else b"false"),))
        finally:
            self.inflight -= 1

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
        if route == "readiness":
            engine = self.engine
            if engine is None or not await asyncio.to_thread(self.ledger.ready):
                return Response(503, encode_json({"status": "not_ready"}), RETRY)
            return Response(200, encode_json({"status": "ready", "shadow_status": engine.shadow_status}))
        headers = scope.get("headers", ())
        self.require_auth(headers)
        if route == "metrics":
            return self.telemetry()
        return await self.decide(headers, receive)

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
            LOG.error("scheduler request %s failed (%s)", request_id, type(exc).__name__)
            response = Response(500, encode_json({
                "error": {"code": "internal_error", "message": "Decision service failed"}, "request_id": request_id,
            }))
        self.requests[route, response.status] += 1
        if route == "decision" or response.status >= 400:
            LOG.info(json.dumps({"event": "scheduler_request", "route": route,
                                 "status": response.status, "request_id": request_id}, separators=(",", ":")))
        headers = [(b"content-type", response.content_type),
                   (b"content-length", str(len(response.body)).encode("ascii")),
                   (b"cache-control", b"no-store"), (b"x-content-type-options", b"nosniff"),
                   (b"x-request-id", request_id.encode("ascii")), *response.headers]
        await send({"type": "http.response.start", "status": response.status, "headers": headers})
        await send({"type": "http.response.body", "body": response.body})


def create_app():
    secret = bearer_from_environment()
    ledger = Ledger(Path(os.environ.get("SCHEDULER_DB", "scheduler.sqlite3")),
                    ttl_seconds=integer_option("SCHEDULER_TTL_SECONDS", 86_400, 60, 604_800),
                    max_rows=integer_option("SCHEDULER_MAX_ROWS", 50_000, 1, 100_000))
    model = os.environ.get("SCHEDULER_MODEL")
    return SchedulerAPI(secret, ledger, None if model == "off" else Path(model) if model else MODEL_DEFAULT)
