"""Consistency guarantees: sharded == whole == post-rollback/retraction recompute.

Also covers file-backed restart coherence and blocking of late replays of
retracted/rollback-invalidated batch keys.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from synchrotron_mono.beamline_packets import CrystalTelemetryFrame, PacketSliceRequest
from synchrotron_mono.optics_wal_ledger import OptimisticConcurrencyError
from synchrotron_mono.pipeline import MonochromatorPipeline
from synchrotron_mono.beam_parity_suite import SyntheticDatasetConfig, generate_crystal_frames


def _versioned(frame: CrystalTelemetryFrame, version: int) -> CrystalTelemetryFrame:
    return CrystalTelemetryFrame(**{**frame.to_dict(), "optics_version": version})


class TestShardBatchRollbackRecomputeParity(unittest.TestCase):
    def test_pipeline_sharded_and_whole_commit_identical(self) -> None:
        frames, cutoff = generate_crystal_frames(
            SyntheticDatasetConfig(beamline_id="BL-CONS", frame_count=48, seed=4242)
        )
        whole = MonochromatorPipeline(":memory:")
        sharded = MonochromatorPipeline(":memory:")
        try:
            r_whole = whole.commit_batch(
                PacketSliceRequest("BL-CONS", "whole", cutoff, frames, 0),
                microbatch_size=100_000,
            )
            r_shard = sharded.commit_batch(
                PacketSliceRequest("BL-CONS", "shard", cutoff, frames, 0),
                microbatch_size=3,
            )
            self.assertEqual(r_whole["canonical_digest"], r_shard["canonical_digest"])
            self.assertEqual(
                r_whole["step_receipt"]["new_pitch_offset_urad"],
                r_shard["step_receipt"]["new_pitch_offset_urad"],
            )
            self.assertEqual(
                r_whole["step_receipt"]["new_roll_offset_urad"],
                r_shard["step_receipt"]["new_roll_offset_urad"],
            )
        finally:
            whole.close()
            sharded.close()

    def test_middle_retraction_recompute_matches_fresh_survivor_sequence(self) -> None:
        frames, cutoff = generate_crystal_frames(
            SyntheticDatasetConfig(beamline_id="BL-CONS", frame_count=48, seed=4242)
        )
        groups = (frames[:16], frames[16:32], frames[32:])

        seq = MonochromatorPipeline(":memory:")
        ref = MonochromatorPipeline(":memory:")
        try:
            r1 = seq.commit_batch(
                PacketSliceRequest("BL-CONS", "b1", cutoff, groups[0], 0)
            )
            v1 = r1["optics_version"]
            r2 = seq.commit_batch(
                PacketSliceRequest("BL-CONS", "b2", cutoff,
                                   tuple(_versioned(f, v1) for f in groups[1]), v1)
            )
            v2 = r2["optics_version"]
            seq.commit_batch(
                PacketSliceRequest("BL-CONS", "b3", cutoff,
                                   tuple(_versioned(f, v2) for f in groups[2]), v2)
            )

            ref1 = ref.commit_batch(
                PacketSliceRequest("BL-CONS", "ref-b1", cutoff, groups[0], 0)
            )
            ref_v1 = ref1["optics_version"]
            ref3 = ref.commit_batch(
                PacketSliceRequest("BL-CONS", "ref-b3", cutoff,
                                   tuple(_versioned(f, ref_v1) for f in groups[2]), ref_v1)
            )

            retract = seq.retract_batch("BL-CONS", "b2")
            recompute = seq.recompute_beamline("BL-CONS")
            self.assertTrue(recompute["consistent"])
            self.assertLessEqual(
                abs(retract["recomputed_pitch_urad"]
                    - ref3["step_receipt"]["new_pitch_offset_urad"]),
                1e-12,
            )
            self.assertLessEqual(
                abs(retract["recomputed_roll_urad"]
                    - ref3["step_receipt"]["new_roll_offset_urad"]),
                1e-12,
            )

            rollback = seq.rollback_beamline("BL-CONS", v1)
            after_rb = seq.recompute_beamline("BL-CONS")
            self.assertTrue(after_rb["consistent"])
            self.assertEqual(rollback["restored_pitch_urad"],
                             r1["revision"]["pitch_offset_urad"])
            self.assertLessEqual(
                abs(rollback["restored_pitch_urad"] - r1["revision"]["pitch_offset_urad"]),
                1e-12,
            )
        finally:
            seq.close()
            ref.close()

    def test_file_backed_reopen_recompute_stays_consistent_after_retraction(self) -> None:
        frames, cutoff = generate_crystal_frames(
            SyntheticDatasetConfig(beamline_id="BL-FILE", frame_count=24, seed=7)
        )
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "consistency.sqlite3")
            pipe = MonochromatorPipeline(db_path=db)
            try:
                r1 = pipe.commit_batch(
                    PacketSliceRequest("BL-FILE", "f-b1", cutoff, frames[:12], 0)
                )
                v1 = r1["optics_version"]
                r2 = pipe.commit_batch(
                    PacketSliceRequest("BL-FILE", "f-b2", cutoff,
                                        tuple(_versioned(f, v1) for f in frames[12:]), v1)
                )
                pipe.retract_batch("BL-FILE", "f-b2")
                self.assertTrue(pipe.recompute_beamline("BL-FILE")["consistent"])
            finally:
                pipe.close()

            reopened = MonochromatorPipeline(db_path=db)
            try:
                report = reopened.recompute_beamline("BL-FILE")
                self.assertTrue(report["consistent"])
                self.assertEqual(report["active_commit_count"], 1)
                # Accumulator loaded from the persisted fence revision agrees.
                state = reopened.get_accumulator_state("BL-FILE")
                self.assertAlmostEqual(
                    state.pitch_offset_urad, report["recomputed_pitch_urad"], places=12
                )
            finally:
                reopened.close()

    def test_replay_of_retracted_batch_key_is_blocked(self) -> None:
        pipe = MonochromatorPipeline(":memory:")
        try:
            frame = CrystalTelemetryFrame(
                "late-f", "BL-REPLAY", "DCM-A", 1000, 142500.0, 18.4, 315.0,
                12.5, 0.04, -0.01,
            )
            pipe.commit_batch(PacketSliceRequest("BL-REPLAY", "old-key", 2000, (frame,), 0))
            pipe.retract_batch("BL-REPLAY", "old-key")
            with self.assertRaises(OptimisticConcurrencyError):
                pipe.commit_batch(
                    PacketSliceRequest("BL-REPLAY", "old-key", 2000, (frame,), 0)
                )
        finally:
            pipe.close()

    def test_batch_key_existence_is_primary_key_lookup(self) -> None:
        pipe = MonochromatorPipeline(":memory:")
        try:
            self.assertFalse(pipe.ledger.batch_key_exists("missing"))
            frame = CrystalTelemetryFrame(
                "f", "BL-KEY", "DCM-A", 1, 142500.0, 18.4, 315.0, 12.5, 0.04, -0.01
            )
            pipe.commit_batch(PacketSliceRequest("BL-KEY", "k1", 10, (frame,), 0))
            self.assertTrue(pipe.ledger.batch_key_exists("k1"))
            self.assertIsNotNone(pipe.ledger.get_commit("k1"))
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
