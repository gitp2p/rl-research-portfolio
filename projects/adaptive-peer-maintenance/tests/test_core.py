import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from peer_maintenance.store import Conflict, Store


HEALTHY = {"neighbors": 10, "lost": 2, "pending": 8, "headroom": 4}


class CoreTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "decisions.sqlite3"
        self.now = 1_800_000_000
        self.store = self.open_store()

    def open_store(self, mode="baseline"):
        store = Store(self.path, mode=mode, ttl_seconds=5, retention_seconds=15, clock=lambda: self.now)
        store.initialize()
        return store

    @staticmethod
    def request(epoch, state=HEALTHY):
        return {"schema_version": 1, "epoch": epoch, "state": state}

    @staticmethod
    def result(decision, *, repairs=1, messages=2, next_state=HEALTHY):
        return {"schema_version": 1, "decision_id": decision["decision_id"],
                "applied_budget": decision["budget"], "successful_repairs": repairs,
                "control_messages": messages, "next_state": next_state}

    def test_concurrent_feedback_writes_one_update(self):
        decision = self.store.lease("node-a", self.request(1))
        payload = self.result(decision)
        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(lambda _: self.store.feedback("node-a", payload), range(16)))
        self.assertTrue(responses[0]["learned"])
        self.assertTrue(all(response == responses[0] for response in responses))
        with closing(sqlite3.connect(self.path)) as database:
            self.assertEqual(database.execute("SELECT count FROM estimates").fetchall(), [(1,)])
        with self.assertRaises(Conflict):
            self.store.feedback("node-a", {**payload, "control_messages": 3})
        with self.assertRaises(Conflict):
            self.store.feedback("node-b", payload)

    def test_restart_and_retention_do_not_reopen_epoch(self):
        request = self.request(1)
        decision = self.store.lease("node-a", request)
        recorded = self.store.feedback("node-a", self.result(decision))
        self.now += 6
        restarted = self.open_store()
        self.assertEqual(restarted.lease("node-a", request), decision)
        self.assertLess(decision["expires_at"], self.now)
        self.assertEqual(restarted.feedback("node-a", self.result(decision)), recorded)
        self.now += 10
        restarted = self.open_store()
        with self.assertRaises(Conflict):
            restarted.lease("node-a", request)
        with self.assertRaises(Conflict):
            restarted.feedback("node-a", self.result(decision))
        self.assertEqual(restarted.lease("node-a", self.request(2))["epoch"], 2)

    def test_adaptive_reuses_supported_actions_from_stored_feedback(self):
        # These two snapshots share a bucket; the baseline chooses different budgets.
        for epoch in range(1, 27):
            low = epoch % 2 == 1
            state = {**HEALTHY, "lost": 1 if low else 2}
            decision = self.store.lease("node-a", self.request(epoch, state))
            self.assertEqual(decision["budget"], 1 if low else 2)
            observed = self.result(decision, repairs=1 if low else 0, messages=1 if low else 128,
                                   next_state={**state, "neighbors": 18 if low else 3})
            self.assertTrue(self.store.feedback("node-a", observed)["learned"])

        adaptive = self.open_store(mode="adaptive")
        choice = adaptive.lease("node-a", self.request(27))
        self.assertEqual((choice["budget"], choice["source"]), (1, "adaptive"))
        cold = adaptive.lease("node-b", self.request(1))
        self.assertEqual((cold["budget"], cold["source"]), (2, "baseline"))
        guardrail = adaptive.lease("node-a", self.request(28, {**HEALTHY, "neighbors": 2, "headroom": 1}))
        self.assertEqual((guardrail["budget"], guardrail["source"]), (1, "guardrail"))
