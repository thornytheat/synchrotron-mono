"""Tests for synchrotron_mono.optics_wal_ledger and cross-module rollback fencing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from synchrotron_mono.beamline_packets import CrystalTelemetryFrame, PacketSliceRequest
from synchrotron_mono.optics_wal_ledger import (
    CommitRecordInput,
    IdempotencyConflictError,
    LedgerNotFoundError,
    OptimisticConcurrencyError,
    OpticsWalLedger,
)
from synchrotron_mono.piezo_grad_sched import OpticsVersionMismatchError
from synchrotron_mono.pipeline import MonochromatorPipeline


def _commit_input(
    batch_key: str,
    expected_ver: int,
    *,
    delta_pitch: float = -0.05,
    delta_roll: float = 0.02,
    new_pitch: float = -0.05,
    new_roll: float = 0.02,
    digest: str = "digest-a",
) -> CommitRecordInput:
    return CommitRecordInput(
        beamline_id="BL07-DCM",
        batch_key=batch_key,
        expected_optics_version=expected_ver,
        step_index=expected_ver + 1,
        mirror_count=4,
        active_frames=8,
        pitch_grad_sum=0.4,
        roll_grad_sum=-0.16,
        weight_sum=1.0,
        delta_pitch_urad=delta_pitch,
        delta_roll_urad=delta_roll,
        new_pitch_offset_urad=new_pitch,
        new_roll_offset_urad=new_roll,
        canonical_digest=digest,
        quarantined_mirrors=(("CRYSTAL-GLITCH", "glitch_grad_outlier_quarantined", 9.5),),
    )


class TestOpticsWalLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = OpticsWalLedger(db_path=":memory:")

    def tearDown(self) -> None:
        self.ledger.close()

    def test_optimistic_concurrency_and_idempotent_replay(self) -> None:
        first = self.ledger.commit_batch(_commit_input("b1", 0, digest="d1"))
        self.assertFalse(first.idempotent_replay)
        self.assertEqual(first.revision.optics_version, 1)

        # Replaying same batch_key + digest must return idempotent_replay without advancing epoch.
        replay = self.ledger.commit_batch(_commit_input("b1", 0, digest="d1"))
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(replay.revision.optics_version, 1)

        # Conflicting digest on same batch_key must raise IdempotencyConflictError.
        with self.assertRaises(IdempotencyConflictError):
            self.ledger.commit_batch(_commit_input("b1", 1, digest="d-corrupt"))

        # Stale expected_optics_version must fail optimistic concurrency check.
        with self.assertRaises(OptimisticConcurrencyError):
            self.ledger.commit_batch(_commit_input("b2-stale", 0, digest="d2"))

    def test_retraction_and_rollback_isolate_stale_accumulators(self) -> None:
        pipe = MonochromatorPipeline(db_path=":memory:")
        try:
            f1 = CrystalTelemetryFrame(
                frame_id="f1",
                beamline_id="BL07-DCM",
                mirror_key="DCM-A",
                ring_cycle_ns=1000,
                bragg_urad=142500.1,
                ln2_flow_lpm=18.4,
                heat_load_w=310.0,
                photon_flux_log=12.4,
                grad_pitch=0.10,
                grad_roll=-0.04,
                optics_version=0,
            )
            r1 = pipe.commit_batch(
                PacketSliceRequest("BL07-DCM", "k1", 2000, (f1,), expected_optics_version=0)
            )
            v1 = r1["optics_version"]

            f2 = CrystalTelemetryFrame(**{**f1.to_dict(), "frame_id": "f2", "optics_version": v1})
            r2 = pipe.commit_batch(
                PacketSliceRequest("BL07-DCM", "k2", 2000, (f2,), expected_optics_version=v1)
            )
            v2 = r2["optics_version"]

            # Late retraction of k2 restores exact pitch offset of k1 and bumps epoch.
            retract = pipe.retract_batch("BL07-DCM", "k2")
            self.assertGreater(retract["new_optics_version"], v2)
            self.assertAlmostEqual(
                retract["recomputed_pitch_urad"],
                r1["revision"]["pitch_offset_urad"],
                places=12,
            )

            # Roll back to v1 and confirm stale downstream writes targeting v2 are blocked.
            rb = pipe.rollback_beamline("BL07-DCM", v1)
            self.assertGreater(rb["new_optics_version"], retract["new_optics_version"])
            with self.assertRaises((OpticsVersionMismatchError, OptimisticConcurrencyError)):
                pipe.commit_batch(
                    PacketSliceRequest("BL07-DCM", "k-stale", 2000, (f2,), expected_optics_version=v2)
                )
        finally:
            pipe.close()

    def test_file_backed_wal_journal_mode_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "optics.sqlite3")
            ledger1 = OpticsWalLedger(db_path=db_file)
            try:
                self.assertEqual(ledger1.get_journal_mode().lower(), "wal")
                ledger1.commit_batch(_commit_input("persist-1", 0, digest="dp1"))
            finally:
                ledger1.close()

            ledger2 = OpticsWalLedger(db_path=db_file)
            try:
                latest = ledger2.get_latest_revision("BL07-DCM")
                self.assertIsNotNone(latest)
                assert latest is not None
                self.assertEqual(latest.optics_version, 1)
                self.assertEqual(len(ledger2.list_quarantine("BL07-DCM")), 1)
            finally:
                ledger2.close()

    def test_rollback_to_zero_invalidates_all_commits(self) -> None:
        self.ledger.commit_batch(_commit_input("b1", 0, new_pitch=-0.1, digest="d1"))
        self.ledger.commit_batch(_commit_input("b2", 1, new_pitch=-0.2, digest="d2"))
        outcome = self.ledger.rollback_to_version("BL07-DCM", 0)
        self.assertEqual(outcome.new_optics_version, 3)
        self.assertEqual(outcome.invalidated_commits, 2)
        self.assertEqual(outcome.restored_pitch_urad, 0.0)
        self.assertEqual(outcome.restored_roll_urad, 0.0)

    def test_missing_commit_or_revision_raises_not_found(self) -> None:
        with self.assertRaises(LedgerNotFoundError):
            self.ledger.retract_commit("BL07-DCM", "missing-key")
        with self.assertRaises(LedgerNotFoundError):
            self.ledger.rollback_to_version("BL07-DCM", 99)

    def test_snapshot_summary_reports_revisions_commits_and_quarantine(self) -> None:
        self.ledger.commit_batch(_commit_input("b1", 0, digest="d1"))
        snap = self.ledger.snapshot_summary("BL07-DCM")
        self.assertEqual(snap["current_optics_version"], 1)
        self.assertEqual(snap["revision_count"], 1)
        self.assertEqual(len(snap["commits"]), 1)
        self.assertEqual(len(snap["quarantined"]), 1)


if __name__ == "__main__":
    unittest.main()
