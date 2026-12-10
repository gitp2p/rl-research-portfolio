from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from uuid import uuid4

from peer_maintenance.agent import MaintenanceAgent, MaintenanceOutcome, _ControllerError


STATE = {"neighbors": 9, "lost": 1, "pending": 2, "headroom": 2}


class Controller:
    def __init__(self):
        self.leases = {}
        self.feedback = []
        self.feedback_available = True
        self.expired = False

    def post(self, path, payload):
        if path == "/v1/leases":
            epoch = payload["epoch"]
            return self.leases.setdefault(epoch, {
                "schema_version": 1, "decision_id": str(uuid4()), "node_id": "worker-1",
                "epoch": epoch, "expires_at": int(time.time()) + (-10 if self.expired else 60),
                "budget": 2, "source": "baseline",
            })
        if path != "/v1/feedback":
            raise AssertionError(path)
        self.feedback.append(payload)
        if not self.feedback_available:
            raise _ControllerError(503)
        return {"schema_version": 1, "decision_id": payload["decision_id"],
                "recorded": True, "learned": payload["applied_budget"] == 2}


class MaintenanceAgentTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.journal = Path(folder.name) / "worker.sqlite3"
        self.token = secrets.token_urlsafe(32)
        self.controller = Controller()
        self.calls = []

    def agent(self, **options):
        agent = MaintenanceAgent("http://127.0.0.1:8080", "worker-1", self.token, self.journal,
                                 allow_loopback_http=True, **options)
        agent._post = self.controller.post
        return agent

    def execute(self, lease):
        self.calls.append(lease)
        return MaintenanceOutcome(lease.budget, 1, 2, STATE)

    def test_recorded_action_survives_restart_and_epoch_is_fenced(self):
        first = self.agent().run_round(1, STATE, self.execute)
        restarted = self.agent()
        self.assertEqual(first.status, "recorded")
        self.assertTrue(first.learned)
        self.assertEqual(restarted.run_round(1, STATE, self.execute), first)
        self.assertEqual(restarted.run_round(1, dict(STATE, lost=2), self.execute).status, "conflict")
        self.assertEqual(restarted.run_round(2, STATE, self.execute).status, "recorded")
        self.assertEqual(restarted.run_round(1, STATE, self.execute).status, "stale_epoch")
        self.assertEqual([lease.epoch for lease in self.calls], [1, 2])

    def test_feedback_is_resumed_with_the_same_payload_after_restart(self):
        self.controller.feedback_available = False
        first = self.agent().run_round(7, STATE, self.execute)
        self.assertEqual(first.status, "feedback_pending")
        self.controller.feedback_available = True
        later = self.agent().run_round(7, STATE, self.execute)
        self.assertEqual(later.status, "recorded")
        self.assertEqual(later.decision_id, first.decision_id)
        self.assertEqual(self.controller.feedback[0], self.controller.feedback[1])
        self.assertEqual(len(self.calls), 1)

    def test_uncertain_action_cannot_be_replayed(self):
        class Interrupted(BaseException):
            pass

        def crash(lease):
            self.calls.append(lease)
            raise Interrupted

        with self.assertRaises(Interrupted):
            self.agent().run_round(4, STATE, crash)
        result = self.agent().run_round(4, STATE, self.execute)
        self.assertEqual(result.status, "execution_uncertain")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.controller.feedback, [])
        self.assertEqual(self.agent().run_round(5, STATE, self.execute).status, "recorded")

    def test_controller_cap_cannot_override_local_limit(self):
        outcome = self.agent(max_budget=1).run_round(1, STATE, self.execute)
        self.assertEqual(outcome.status, "recorded")
        self.assertFalse(outcome.learned)
        self.assertEqual(self.calls[0].budget, 1)
        self.assertEqual(self.controller.feedback[0]["applied_budget"], 1)

    def test_expired_lease_cannot_invoke_callback(self):
        self.controller.expired = True
        result = self.agent().run_round(1, STATE, self.execute)
        self.assertEqual(result.status, "expired")
        self.assertEqual(self.calls, [])
        self.assertEqual(self.controller.feedback, [])

    def test_round_lock_serializes_independent_agent_instances(self):
        entered = Event()
        proceed = Event()

        def paused(lease):
            entered.set()
            if not proceed.wait(4):
                raise TimeoutError
            return self.execute(lease)

        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(self.agent().run_round, 1, STATE, paused)
            try:
                self.assertTrue(entered.wait(2))
                self.assertEqual(self.agent().run_round(2, STATE, self.execute).status, "busy")
            finally:
                proceed.set()
            self.assertEqual(first.result(2).status, "recorded")
        self.assertEqual([lease.epoch for lease in self.calls], [1])

    def test_plaintext_is_only_allowed_for_explicit_ip_loopback(self):
        for origin, allow in (("http://127.0.0.1", False), ("http://localhost", True),
                              ("http://192.0.2.10", True), ("https://user:secret@example.test", False)):
            with self.assertRaises(ValueError):
                MaintenanceAgent(origin, "worker-1", self.token, self.journal, allow_loopback_http=allow)
