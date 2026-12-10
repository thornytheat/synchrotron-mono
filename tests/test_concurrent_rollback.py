"""Concurrency guarantees for rollback racing late old-epoch messages."""

from __future__ import annotations

import threading
import unittest

from synchrotron_mono.beamline_packets import CrystalTelemetryFrame, PacketSliceRequest
from synchrotron_mono.optics_wal_ledger import OptimisticConcurrencyError
from synchrotron_mono.piezo_grad_sched import OpticsVersionMismatchError
from synchrotron_mono.pipeline import MonochromatorPipeline


def _frame(fid: str, *, version: int = 0, cycle: int = 1000) -> CrystalTelemetryFrame:
    return CrystalTelemetryFrame(
        fid, "BL-RACE-TEST", "DCM-A", cycle, 142500.1, 18.4, 315.0,
        12.5, 0.04, -0.01, optics_version=version,
    )


class TestRollbackLateMessageConcurrency(unittest.TestCase):
    def test_pipeline_concurrency_drill_invariants(self) -> None:
        pipeline = MonochromatorPipeline(db_path=":memory:")
        try:
            report = pipeline.run_concurrency_drill(duration_seconds=0.15)
            self.assertTrue(report["passed"], msg=report)
            self.assertEqual(report["unexpected"], 0)
            self.assertEqual(report["active_late_commits"], [])
            self.assertTrue(report["final_stale_blocked"])
            self.assertGreater(report["blocked"], 0)
        finally:
            pipeline.close()

    def test_threaded_rollback_and_late_commits_never_leak_stale_result(self) -> None:
        pipeline = MonochromatorPipeline(db_path=":memory:")
        try:
            base = pipeline.commit_batch(
                PacketSliceRequest(
                    "BL-RACE-TEST", "base", 10**12, (_frame("base"),), 0
                ),
                microbatch_size=1,
            )
            base_version = int(base["optics_version"])
            stop = threading.Event()
            errors: list[BaseException] = []
            committed_keys: list[str] = []
            commit_lock = threading.Lock()

            def late_worker(wid: int) -> None:
                idx = 0
                while not stop.is_set():
                    idx += 1
                    key = f"late-{wid}-{idx}"
                    try:
                        pipeline.commit_batch(
                            PacketSliceRequest(
                                "BL-RACE-TEST", key, 10**12,
                                (_frame(f"{key}-f", version=base_version, cycle=2000 + idx),),
                                base_version,
                            ),
                            microbatch_size=1,
                        )
                        with commit_lock:
                            committed_keys.append(key)
                    except (OpticsVersionMismatchError, OptimisticConcurrencyError):
                        pass
                    except BaseException as exc:  # surface any unexpected failure
                        errors.append(exc)

            threads = [threading.Thread(target=late_worker, args=(w,), daemon=True) for w in range(4)]
            for thread in threads:
                thread.start()
            for _ in range(8):
                pipeline.rollback_beamline("BL-RACE-TEST", base_version)
            stop.set()
            for thread in threads:
                thread.join(timeout=5.0)

            self.assertEqual(errors, [])
            snapshot = pipeline.get_revisions("BL-RACE-TEST")
            active_late = [
                c["batch_key"] for c in snapshot["commits"]
                if not c["retracted"] and c["batch_key"].startswith("late-")
            ]
            self.assertEqual(active_late, [])
            # Every late commit that won the race was invalidated by a rollback.
            for key in committed_keys:
                record = next(c for c in snapshot["commits"] if c["batch_key"] == key)
                self.assertTrue(record["retracted"], msg=f"{key} survived rollback")
            # A fresh stale-epoch write after the race is still blocked.
            with self.assertRaises((OpticsVersionMismatchError, OptimisticConcurrencyError)):
                pipeline.commit_batch(
                    PacketSliceRequest(
                        "BL-RACE-TEST", "post-race-stale", 10**12,
                        (_frame("post-race-f", version=base_version, cycle=9999),),
                        base_version,
                    )
                )
        finally:
            pipeline.close()

    def test_concurrent_rollbacks_are_linearizable(self) -> None:
        pipeline = MonochromatorPipeline(db_path=":memory:")
        try:
            pipeline.commit_batch(
                PacketSliceRequest("BL-RB", "b0", 10, (_frame("b0"),), 0)
            )
            errors: list[BaseException] = []

            def roller(idx: int) -> None:
                try:
                    pipeline.rollback_beamline("BL-RB", 1)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=roller, args=(i,)) for i in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=5.0)
            self.assertEqual(errors, [])
            snapshot = pipeline.get_revisions("BL-RB")
            # One base revision + eight monotonic fencing revisions.
            self.assertEqual(snapshot["current_optics_version"], 9)
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
