from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from peer_maintenance.overlay_store import OverlayConflict, OverlayInvalid, OverlayStore, OverlayUnavailable


class OverlayStoreTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "overlay.sqlite3"
        self.now = 1_800_000_000

    def open_store(self, **options):
        store = OverlayStore(self.path, clock=lambda: self.now, **options)
        store.initialize()
        return store

    def test_concurrent_duplicates_enqueue_one_fanout(self):
        store = self.open_store()
        message_id = str(uuid4())
        with ThreadPoolExecutor(max_workers=8) as pool:
            writes = list(pool.map(lambda _: store.record(message_id, "Hello", 3, ["node-a", "node-b"]), range(16)))
        self.assertEqual(sum(writes), 1)
        self.assertFalse(store.record(message_id, "Hello", 1, ["node-c"]))
        self.assertEqual(store.lookup(message_id)["hops"], 3)
        self.assertEqual([(row["peer_id"], row["hops"], row["attempts"]) for row in store.due()],
                         [("node-a", 2, 0), ("node-b", 2, 0)])
        with self.assertRaises(OverlayConflict):
            store.record(message_id, "Conflicting content", 3, [])
        self.assertEqual(store.lookup(message_id)["message"], "Hello")

    def test_epoch_and_delivery_state_survive_restart(self):
        store = self.open_store(max_attempts=2)
        self.assertEqual(store.next_epoch(), 1)
        message_id = str(uuid4())
        store.record(message_id, "Durable", 1, ["node-a", "node-b"])
        self.assertTrue(store.sent(message_id, "node-a"))
        self.assertFalse(store.sent(message_id, "node-a"))
        self.assertTrue(store.retry(message_id, "node-b"))

        reopened = self.open_store(max_attempts=2)
        self.assertTrue(reopened.ready())
        self.assertEqual(reopened.next_epoch(), 2)
        self.assertEqual(reopened.lookup(message_id)["message"], "Durable")
        self.assertEqual(reopened.due(), [])
        self.now += 1
        self.assertEqual(reopened.due(), [{"message_id": message_id, "message": "Durable", "hops": 0,
                                           "peer_id": "node-b", "attempts": 1}])
        self.assertFalse(reopened.retry(message_id, "node-b"))
        self.assertEqual(reopened.due(), [])
        self.assertIsNotNone(reopened.lookup(message_id))

    def test_capacity_failure_rolls_back_and_expiry_reclaims_fanout(self):
        store = self.open_store(retention_seconds=3, max_events=1, max_outbox=1)
        first = str(uuid4())
        with self.assertRaises(OverlayUnavailable):
            store.record(first, "Too many peers", 2, ["node-a", "node-b"])
        self.assertIsNone(store.lookup(first))
        self.assertEqual(store.due(), [])
        self.assertTrue(store.record(first, "First", 2, ["node-a"]))
        second = str(uuid4())
        with self.assertRaises(OverlayUnavailable):
            store.record(second, "Second", 2, ["node-a"])

        self.now += 3
        self.assertIsNone(store.lookup(first))
        self.assertEqual(store.due(), [])
        self.assertTrue(store.record(second, "Second", 0, ["node-a"]))
        self.assertEqual(store.due(), [])

    def test_rejects_unbounded_or_nonprintable_payload(self):
        store = self.open_store()
        message_id = str(uuid4())
        with self.assertRaises(OverlayInvalid):
            store.record(message_id, "Line one\nLine two", 2, [])
        with self.assertRaises(OverlayInvalid):
            store.record(message_id, "🙂" * 1025, 2, [])
        with self.assertRaises(OverlayInvalid):
            store.record(message_id, "Bad hop count", True, [])
        self.assertIsNone(store.lookup(message_id))
