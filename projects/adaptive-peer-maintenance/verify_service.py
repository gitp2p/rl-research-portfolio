"""Check the running controller's HTTP contract, isolation, and durable retries."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from peer_maintenance.agent import MaintenanceAgent, MaintenanceOutcome


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = build_opener(ProxyHandler({}), NoRedirect())


def request(base, path, token=None, node_id=None, value=None, raw=None):
    data = raw if raw is not None else json.dumps(value).encode() if value is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if node_id is not None:
        headers["X-Node-ID"] = node_id
    req = Request(base + path, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        response = OPENER.open(req, timeout=5)
    except HTTPError as error:
        response = error
    with response:
        body = response.read(65_536)
        if response.headers.get("Content-Type", "").startswith("application/json"):
            body = json.loads(body)
        return response.code, body


def verify(base, secrets, record=None):
    first, second = ("node-a", "node-b")
    a = secrets["nodes"][first]
    b = secrets["nodes"][second]
    for probe in ("/healthz", "/readyz"):
        assert request(base, probe)[0] == 200, probe
    if record is not None:
        assert request(base, "/v1/leases", a, first, record["lease"]) == (200, record["decision"])
        assert request(base, "/v1/feedback", a, first, record["feedback"]) == (200, record["receipt"])
        print("Lease and feedback receipts survived controller replacement.")
        return record

    state = {"neighbors": 10, "lost": 2, "pending": 3, "headroom": 3}
    lease = {"schema_version": 1, "epoch": time_ns() // 1000, "state": state}
    assert request(base, "/v1/leases", value=lease)[0] == 401
    assert request(base, "/v1/leases", a, second, lease)[0] == 401
    assert request(base, "/v1/leases", a, first, raw=b"{")[0] == 400
    assert request(base, "/v1/leases", a, first, raw=b" " * 20_000)[0] == 413
    assert request(base, "/v1/leases", a, first, {**lease, "state": {**state, "headroom": -1}})[0] == 422

    with ThreadPoolExecutor(max_workers=6) as pool:
        queued = [pool.submit(request, base, "/v1/leases", a, first, lease) for _ in range(6)]
        replies = [future.result() for future in queued]
    status, decision = replies[0]
    assert status == 200 and all(result == (status, decision) for result in replies), replies
    assert decision["node_id"] == first and decision["epoch"] == lease["epoch"]
    budget = decision["budget"]
    assert budget in (0, 1, 2) and budget <= min(state["pending"], state["headroom"])
    assert request(base, "/v1/leases", a, first, {**lease, "state": {**state, "pending": 2}})[0] == 409

    success = min(budget, 1)
    feedback = {
        "schema_version": 1, "decision_id": decision["decision_id"], "applied_budget": budget,
        "successful_repairs": success, "control_messages": budget,
        "next_state": {**state, "neighbors": state["neighbors"] + success, "pending": state["pending"] - success},
    }
    assert request(base, "/v1/feedback", b, second, feedback)[0] in (404, 409, 422)
    reply = request(base, "/v1/feedback", a, first, feedback)
    assert reply[0] == 200 and reply[1]["recorded"] is True and reply[1]["learned"] is True
    assert request(base, "/v1/feedback", a, first, feedback) == reply
    assert request(base, "/v1/feedback", a, first, {**feedback, "control_messages": budget + 1})[0] == 409
    assert request(base, "/metrics", a)[0] == 401
    code, metrics = request(base, "/metrics", secrets["metrics_token"])
    assert code == 200 and b"# TYPE " in metrics
    assert a.encode() not in metrics and first.encode() not in metrics
    print("Authentication, schema and size limits, concurrent leases, feedback, and metrics passed.")
    verify_worker(base, b)
    return {"lease": lease, "decision": decision, "feedback": feedback, "receipt": reply[1]}


def verify_worker(base, token):
    state = {"neighbors": 5, "lost": 2, "pending": 3, "headroom": 3}
    epoch = time_ns() // 1000
    applied = []

    def apply_optional(lease):
        applied.append(lease.decision_id)
        assert 0 < lease.budget <= 3
        return MaintenanceOutcome(lease.budget, 1, lease.budget, {**state, "neighbors": 6, "pending": 2})

    with TemporaryDirectory() as directory:
        journal = Path(directory) / "worker.sqlite3"
        for _ in range(2):
            worker = MaintenanceAgent(base, "node-b", token, journal, allow_loopback_http=True)
            result = worker.run_round(epoch, state, apply_optional)
            assert result.status == "recorded", result
    assert len(applied) == 1
    print("Worker applied one lease across two SDK instances sharing a journal.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8095")
    parser.add_argument("--secrets-file", type=Path, required=True)
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--record-out", type=Path)
    outputs.add_argument("--verify-restart", type=Path)
    args = parser.parse_args()
    url = urlsplit(args.base_url)
    if (url.scheme != "http" or url.hostname != "127.0.0.1" or url.username is not None
            or url.path not in ("", "/") or url.query or url.fragment):
        parser.error("The smoke check requires a loopback http://127.0.0.1 endpoint")
    secrets = json.loads(args.secrets_file.read_text(encoding="utf-8"))
    record = json.loads(args.verify_restart.read_text(encoding="utf-8")) if args.verify_restart else None
    verified = verify(args.base_url.rstrip("/"), secrets, record)
    if args.record_out is not None:
        with args.record_out.open("x", encoding="utf-8") as output:
            json.dump(verified, output)


if __name__ == "__main__":
    main()
