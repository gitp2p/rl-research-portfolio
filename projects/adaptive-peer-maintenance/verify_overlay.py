"""Check the running three-node TLS overlay, controller outage, and durable node state."""

from argparse import ArgumentParser
from http.client import HTTPSConnection, HTTPException
import json
import os
from pathlib import Path
import secrets
import ssl
import time
from uuid import UUID


NODES = ("node-a", "node-b", "node-c")
LINKS = {"node-a": ["node-b"], "node-b": ["node-a", "node-c"], "node-c": ["node-b"]}
MAX_RESPONSE = 64 * 1024


class VerificationError(Exception):
    """A deployment check did not meet the expected contract."""


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def read_json(path):
    with path.open("rb") as source:
        data = source.read(MAX_RESPONSE + 1)
    require(len(data) <= MAX_RESPONSE, "Local JSON file exceeds the size limit")
    value = json.loads(data)
    require(isinstance(value, dict), "Local JSON must be an object")
    return value


def eventually(description, check, timeout=40):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.25)
    raise VerificationError(f"Timed out waiting for {description}")


class Overlay:
    def __init__(self, config, controller_port, node_ports):
        self.context = ssl.create_default_context(cafile=str(config / "ca.pem"))
        self.ports = dict(zip(("controller", *NODES), (controller_port, *node_ports), strict=True))
        self.operators = {node: read_json(config / f"{node}.json")["operator_token"] for node in NODES}
        self.metrics_token = read_json(config / "controller.json")["metrics_token"]

    def request(self, service, path, *, token=None, payload=None, expected=(200,), text=False):
        headers = {"Accept": "text/plain" if text else "application/json"}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        if payload is not None:
            headers["Content-Type"] = "application/json"
        connection = HTTPSConnection("127.0.0.1", self.ports[service], context=self.context, timeout=3)
        try:
            method = "POST" if payload is not None else "GET"
            body = None if payload is None else json.dumps(payload).encode("utf-8")
            connection.request(method, path, body=body, headers=headers)
            with connection.getresponse() as response:
                require(response.status in expected, f"{service} {method} {path} returned HTTP {response.status}")
                data = response.read(MAX_RESPONSE + 1)
                require(len(data) <= MAX_RESPONSE, "Response exceeds the size limit")
                if response.status >= 400:
                    return None
                return data.decode("utf-8") if text else json.loads(data)
        finally:
            connection.close()

    def node(self, name):
        return self.request(name, "/v1/node", token=self.operators[name])

    def event(self, node, event):
        return self.request(node, f"/v1/events/{event['message_id']}", token=self.operators[node], expected=(200, 404))

    def check_delivery(self, event):
        for node in NODES:
            row = eventually(f"the event on {node}", lambda: self.event(node, event))
            require(row["message_id"] == event["message_id"] and row["message"] == event["message"],
                    f"Event content on {node} did not match the sender")

    def publish(self, phase):
        message = f"overlay verification {phase} {secrets.token_hex(8)}"
        published = self.request("node-a", "/v1/events", token=self.operators["node-a"],
                                 payload={"message": message}, expected=(200, 201, 202))
        require(isinstance(published["message_id"], str), "Node returned an invalid event ID")
        message_id = str(UUID(published["message_id"]))
        require(message_id == published["message_id"], "Node returned a noncanonical event ID")
        event = {"message_id": message_id, "message": message}
        self.check_delivery(event)
        return event

    def check_active(self):
        for service in ("controller", *NODES):
            self.request(service, "/readyz")
        self.request("node-a", "/v1/node", token=self.operators["node-c"], expected=(401, 403))
        self.request("controller", "/metrics", expected=(401, 403))

        def repaired():
            node = self.node("node-b")
            return (node["active_peers"] == LINKS["node-b"] and node["optional_repairs_total"] > 0
                    and node["learned_optional_repairs_total"] > 0)

        eventually("node B's optional second-link lease and applied feedback", repaired)
        for node, peers in LINKS.items():
            eventually(f"configured links on {node}", lambda: self.node(node)["active_peers"] == peers)
        metrics = self.request("controller", "/metrics", token=self.metrics_token, text=True)
        counts = [line.split()[-1] for line in metrics.splitlines()
                  if line.startswith('peer_maintenance_feedback_responses_total{learned="true"} ')]
        require(len(counts) == 1 and float(counts[0]) > 0, "Controller did not record learning feedback")
        return self.publish("active")

    def check_controller_down(self, event):
        try:
            self.request("controller", "/readyz")
        except (ConnectionError, TimeoutError):
            pass
        else:
            raise VerificationError("Stop the controller before checking controller downtime")
        for node in NODES:
            self.request(node, "/readyz")

        def optional_work_paused():
            status = self.node("node-b")
            return status if (status.get("last_round") or {}).get("status") == "controller_unavailable" else None

        before = eventually("node B's closed optional maintenance decision", optional_work_paused)
        self.check_delivery(event)
        self.publish("controller-down")
        require(self.node("node-b")["optional_repairs_total"] == before["optional_repairs_total"],
                "Node B advanced optional maintenance while its controller was stopped")

    def check_replacement(self, event):
        for service in ("controller", *NODES):
            self.request(service, "/readyz")
        self.check_delivery(event)
        for node, peers in LINKS.items():
            eventually(f"restored links on {node}", lambda: self.node(node)["active_peers"] == peers)
        self.publish("after-replacement")


def load_receipt(path):
    event = read_json(path)
    require(event.keys() == {"message_id", "message"} and all(isinstance(value, str) for value in event.values()),
            "Invalid receipt")
    require(str(UUID(event["message_id"])) == event["message_id"], "Receipt does not contain a canonical event ID")
    return event


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--controller-port", type=int, default=os.environ.get("PEER_RL_OVERLAY_CONTROLLER_PORT", "18095"))
    for role, port in zip("abc", range(18096, 18099), strict=True):
        parser.add_argument(f"--node-{role}-port", type=int, default=os.environ.get(f"PEER_RL_NODE_{role.upper()}_PORT", port))
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--record-out", type=Path, help="save a new event receipt for later checks")
    phase.add_argument("--verify-controller-down", type=Path, metavar="RECEIPT")
    phase.add_argument("--verify-restart", type=Path, metavar="RECEIPT")
    args = parser.parse_args()
    try:
        ports = (args.controller_port, args.node_a_port, args.node_b_port, args.node_c_port)
        require(all(1 <= port <= 65535 for port in ports) and len(set(ports)) == len(ports), "Ports must be distinct and valid")
        overlay = Overlay(args.config_dir, args.controller_port, ports[1:])
        if args.verify_controller_down:
            overlay.check_controller_down(load_receipt(args.verify_controller_down))
            print("Verified TLS multi-hop delivery with the controller stopped.")
        elif args.verify_restart:
            overlay.check_replacement(load_receipt(args.verify_restart))
            print("Verified retained delivery and new TLS broadcasts after node replacement.")
        else:
            event = overlay.check_active()
            if args.record_out:
                with args.record_out.open("x", encoding="utf-8") as receipt:
                    json.dump(event, receipt)
                    receipt.write("\n")
            print("Verified isolated credentials, TLS A→B→C delivery, and node B's applied maintenance feedback.")
    except VerificationError as exc:
        parser.exit(1, f"Overlay verification failed: {exc}\n")
    except (ValueError, KeyError, TypeError, RecursionError, HTTPException, OSError):
        parser.exit(1, "Overlay verification failed while reading configuration or making a verified TLS request.\n")


if __name__ == "__main__":
    main()
