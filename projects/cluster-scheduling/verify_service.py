"""Exercise the scheduler over HTTP, including replay after a container replacement."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4


class CheckError(Exception):
    """A service contract check failed."""


def require(condition, message):
    if not condition:
        raise CheckError(message)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class SchedulerClient:
    def __init__(self, base_url, token):
        url = urlsplit(base_url)
        require(url.hostname is not None and url.username is None and url.password is None
                and url.path in ("", "/") and not url.query and not url.fragment,
                "base URL must contain only an HTTP origin")
        require(url.scheme == "https" or (url.scheme == "http" and url.hostname in ("127.0.0.1", "::1")),
                "use HTTPS for a non-loopback service")
        self.base_url = base_url.rstrip("/")
        self.token = token

    def request(self, path, status, *, auth=True, key=None, body=None, content_type="application/json"):
        headers = {"Authorization": f"Bearer {self.token}"} if auth else {}
        if key is not None:
            headers["Idempotency-Key"] = key
        if body is not None:
            headers["Content-Type"] = content_type
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
        request = Request(self.base_url + path, data=body, headers=headers)
        opener = build_opener(ProxyHandler({}), NoRedirect())
        try:
            response = opener.open(request, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            require(response.code == status, f"{request.get_method()} {path} returned HTTP {response.code}, expected {status}")
            content = response.read(131_073)
            require(len(content) <= 131_072, f"{path} exceeded the verifier response limit")
            if response.headers.get_content_type() == "application/json":
                content = json.loads(content)
            return content, response.headers

    def wait_ready(self, expect_shadow):
        deadline = time.monotonic() + 30
        while True:
            try:
                data, _ = self.request("/readyz", 200, auth=False)
            except (CheckError, URLError, OSError) as exc:
                if time.monotonic() > deadline:
                    raise CheckError("the readiness endpoint did not become healthy in 30 seconds") from exc
                time.sleep(0.25)
            else:
                require(data.get("status") == "ready", "unexpected readiness status")
                require(data.get("shadow_status") == expect_shadow, "unexpected shadow readiness status")
                return

    def decide(self, snapshot, key, status=200):
        return self.request("/v1/decisions", status, key=key, body=snapshot)


def check_action(action, snapshot, *, must_dispatch=False):
    if action["type"] == "wait":
        require(not must_dispatch, "primary policy waited despite the available fixture placement")
        return
    require(action["type"] == "dispatch", "unrecognized decision action")
    jobs = {job["id"]: job for job in snapshot["queue"]}
    workers = {worker["id"]: worker for worker in snapshot["workers"]}
    job = jobs[action["job_id"]]
    worker = workers[action["worker_id"]]
    for resource in ("cpu", "memory"):
        occupied = sum(running[resource] for running in worker["running"])
        require(occupied + job[resource] <= worker[resource], f"decision exceeds worker {resource} capacity")


def verify(client, snapshot, expect_shadow):
    client.wait_ready(expect_shadow)
    health, _ = client.request("/healthz", 200, auth=False)
    require(health.get("status") == "ok", "unexpected liveness status")
    client.request("/metrics", 401, auth=False)
    client.request("/v1/decisions", 401, auth=False, key=uuid4().hex, body=snapshot)
    client.request("/v1/decisions", 400, key=uuid4().hex, body=b"{malformed")
    client.request("/v1/decisions", 413, key=uuid4().hex, body=b" " * 65_537)
    client.request("/v1/decisions", 415, key=uuid4().hex, body=snapshot, content_type="text/plain")
    client.decide({**snapshot, "schema_version": 999}, uuid4().hex, 422)

    key = uuid4().hex
    first, first_headers = client.decide(snapshot, key)
    require(first.get("schema_version") == 1 and first.get("decision_id"), "missing decision identity or schema")
    require(first_headers.get("Idempotency-Replayed") == "false", "new decision did not report a cache miss")
    check_action(first["action"], snapshot, must_dispatch=True)
    shadow = first["shadow"]
    if expect_shadow == "ready":
        require(shadow.get("status") == "scored" and shadow.get("model_version"), "fixture was not shadow-scored")
        check_action(shadow["action"], snapshot)
        require(shadow.get("matches_primary") == (shadow["action"] == first["action"]), "inconsistent shadow match flag")
    else:
        require(shadow.get("status") == expect_shadow, "unexpected shadow decision status")
    replay, replay_headers = client.decide(snapshot, key)
    require(replay == first and replay_headers.get("Idempotency-Replayed") == "true", "repeated request changed the decision")
    client.decide({**snapshot, "queue": []}, key, 409)

    simultaneous_key = uuid4().hex
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: client.decide(snapshot, simultaneous_key), range(6)))
    require(all(result == results[0][0] for result, _ in results), "parallel retries returned different decisions")
    flags = sorted(headers.get("Idempotency-Replayed", "") for _, headers in results)
    require(flags == ["false", "true", "true", "true", "true", "true"], "parallel retries did not produce exactly one decision")
    metrics, headers = client.request("/metrics", 200)
    require(headers.get_content_type() == "text/plain" and b"scheduler_" in metrics, "scheduler metrics missing")
    print("Verified readiness, authorization, input limits, feasible decisions, shadow mode, concurrent idempotency and metrics.")
    return {"key": key, "decision": first}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path,
                        default=Path(__file__).with_name("service") / "examples" / "snapshot.json")
    parser.add_argument("--expect-shadow", choices=("ready", "disabled", "unavailable"), default="ready")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--record-out", type=Path, help="save the first decision for a later persistence check")
    phase.add_argument("--verify-restart", type=Path, help="check an earlier decision still replays")
    args = parser.parse_args()
    try:
        with args.token_file.open(encoding="ascii") as file:
            token = file.read(4097).strip()
        require(32 <= len(token) <= 4096, "invalid token file length")
        client = SchedulerClient(args.base_url, token)
        snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
        if args.verify_restart:
            recorded = json.loads(args.verify_restart.read_text(encoding="utf-8"))
            client.wait_ready(args.expect_shadow)
            actual, headers = client.decide(snapshot, recorded["key"])
            require(actual == recorded["decision"] and headers.get("Idempotency-Replayed") == "true",
                    "the previous decision was not replayed after service replacement")
            print("Verified the first decision persists across service replacement.")
        else:
            recorded = verify(client, snapshot, args.expect_shadow)
            if args.record_out:
                with args.record_out.open("x", encoding="utf-8") as file:
                    json.dump(recorded, file)
    except (CheckError, KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")


if __name__ == "__main__":
    main()
