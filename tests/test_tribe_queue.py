"""Queue claim, recovery, and no-double-claim guarantees."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest

from tribe_inference.queue import CLAIMED, DONE, FAILED, PENDING, JobQueue


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.queue = JobQueue(os.path.join(self.directory.name, "queue"))

    def tearDown(self):
        self.directory.cleanup()

    def test_entries_are_claimed_in_fifo_order(self):
        for index in range(5):
            self.queue.enqueue(f"run_{index}", {"index": index})
        claimed = [self.queue.claim("w1") for _ in range(5)]
        self.assertEqual([entry.run_id for entry in claimed],
                         [f"run_{index}" for index in range(5)])

    def test_an_empty_queue_returns_none(self):
        self.assertIsNone(self.queue.claim("w1"))

    def test_exactly_one_worker_wins_a_contested_entry(self):
        # The core safety property: the source name is the lock.
        self.queue.enqueue("run_contested", {})
        winners: list[str] = []
        lock = threading.Lock()
        barrier = threading.Barrier(8)

        def attempt(worker_id: str) -> None:
            barrier.wait()
            entry = self.queue.claim(worker_id)
            if entry is not None:
                with lock:
                    winners.append(worker_id)

        threads = [threading.Thread(target=attempt, args=(f"w{i}",)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(len(winners), 1, f"expected one winner, got {winners}")

    def test_many_entries_are_each_claimed_exactly_once(self):
        for index in range(24):
            self.queue.enqueue(f"run_{index:03d}", {})

        seen: list[str] = []
        lock = threading.Lock()
        failures: list[str] = []

        def drain(worker_id: str) -> None:
            try:
                while True:
                    entry = self.queue.claim(worker_id)
                    if entry is None:
                        return
                    with lock:
                        seen.append(entry.run_id)
                    # Completing inside the drain is what exposed the original
                    # defect: a worker could settle and release a run while
                    # another was mid-scan, and the run was handed out twice.
                    self.queue.complete(entry, worker_id)
            except Exception as error:  # noqa: BLE001
                with lock:
                    failures.append(repr(error))

        threads = [threading.Thread(target=drain, args=(f"w{i}",)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(failures, [])
        self.assertEqual(len(set(seen)), 24, "an entry was lost")
        self.assertEqual(len(seen), 24, "an entry was claimed twice")

    def test_contention_stays_exact_across_repeated_rounds(self):
        # The double-claim reproduced roughly one round in three, so a single
        # round is not enough evidence.
        for round_index in range(6):
            queue = JobQueue(os.path.join(self.directory.name, f"round-{round_index}"))
            for index in range(12):
                queue.enqueue(f"run_{index:03d}", {})

            seen: list[str] = []
            lock = threading.Lock()
            barrier = threading.Barrier(6)

            def drain(worker_id: str, queue=queue, barrier=barrier) -> None:
                barrier.wait()
                while True:
                    entry = queue.claim(worker_id)
                    if entry is None:
                        return
                    with lock:
                        seen.append(entry.run_id)
                    queue.complete(entry, worker_id)

            threads = [threading.Thread(target=drain, args=(f"w{i}",)) for i in range(6)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            self.assertEqual(len(seen), 12, f"round {round_index} claimed an entry twice")
            self.assertEqual(len(set(seen)), 12, f"round {round_index} lost an entry")

    def test_completing_moves_the_entry_and_clears_the_claim(self):
        self.queue.enqueue("run_done", {})
        entry = self.queue.claim("w1")
        assert entry is not None
        self.queue.complete(entry, "w1")

        counts = self.queue.counts()
        self.assertEqual(counts[DONE], 1)
        self.assertEqual(counts[CLAIMED], 0)
        self.assertEqual(counts[PENDING], 0)

    def test_failing_records_the_error(self):
        self.queue.enqueue("run_bad", {})
        entry = self.queue.claim("w1")
        assert entry is not None
        self.queue.fail(entry, "w1", {"code": "prediction_invalid"})
        self.assertEqual(self.queue.counts()[FAILED], 1)

    def test_a_lost_worker_has_its_entry_requeued(self):
        self.queue.enqueue("run_orphan", {"payload": 1})
        entry = self.queue.claim("ghost")
        assert entry is not None
        self.assertEqual(self.queue.counts()[CLAIMED], 1)

        # No heartbeat was ever written for "ghost", so it reads as dead.
        recovered = self.queue.recover_stale()
        self.assertEqual(recovered, ["run_orphan"])

        counts = self.queue.counts()
        self.assertEqual(counts[PENDING], 1)
        self.assertEqual(counts[CLAIMED], 0)

        requeued = self.queue.claim("w2")
        assert requeued is not None
        self.assertEqual(requeued.attempt, 1)

    def test_a_live_worker_keeps_its_claim(self):
        self.queue.enqueue("run_live", {})
        self.queue.heartbeat("w1")
        self.queue.claim("w1")

        self.assertEqual(self.queue.recover_stale(), [])
        self.assertEqual(self.queue.counts()[CLAIMED], 1)

    def test_repeated_loss_eventually_abandons_the_entry(self):
        self.queue.enqueue("run_cursed", {})
        for _ in range(4):
            entry = self.queue.claim("ghost")
            if entry is None:
                break
            self.queue.recover_stale()

        counts = self.queue.counts()
        self.assertEqual(counts[FAILED], 1)
        self.assertEqual(counts[PENDING], 0)

    def test_heartbeat_freshness_decides_liveness(self):
        self.queue.heartbeat("w1")
        path = os.path.join(self.queue.root, "workers", "w1.alive")
        self.assertTrue(os.path.exists(path))

        stale = time.time() - 3600
        os.utime(path, (stale, stale))
        self.queue.enqueue("run_stale", {})
        self.queue.claim("w1")
        self.assertEqual(self.queue.recover_stale(), ["run_stale"])

    def test_an_unsafe_run_id_is_refused(self):
        from tribe_inference.errors import QueueError

        for run_id in ("", "../escape", "a/b", "a\\b"):
            with self.assertRaises(QueueError, msg=run_id):
                self.queue.enqueue(run_id, {})


if __name__ == "__main__":
    unittest.main()
