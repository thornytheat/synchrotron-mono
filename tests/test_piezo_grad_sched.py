"""Tests for synchrotron_mono.piezo_grad_sched."""

from __future__ import annotations

import math
import unittest

from synchrotron_mono.mirror_shard_fold import MirrorShardReducer, WeightedGradientItem
from synchrotron_mono.piezo_grad_sched import (
    OpticsVersionMismatchError,
    PiezoGradientScheduler,
    PiezoStepConfig,
    clip_gradient_l2,
    compute_injection_decay_lr,
)


class TestPiezoGradSched(unittest.TestCase):
    def setUp(self) -> None:
        self.reducer = MirrorShardReducer()
        self.scheduler = PiezoGradientScheduler(
            PiezoStepConfig(
                base_lr=0.4,
                decay_rate=0.1,
                min_lr=0.02,
                max_grad_norm=0.5,
            )
        )

    def test_microbatch_equivalence_and_optics_version_fence(self) -> None:
        items = (
            WeightedGradientItem("f1", "DCM-A", 1.2, -0.4, 1.0),
            WeightedGradientItem("f2", "DCM-B", -0.2, 0.9, 1.0),
            WeightedGradientItem("f3", "VFM-A", 0.7, 0.3, 1.0),
            WeightedGradientItem("f4", "HFM-B", 0.3, -0.2, 1.0),
        )
        full_fold = self.reducer.fold_items("BL07-DCM", items)
        micro_folds = [self.reducer.fold_items("BL07-DCM", (item,)) for item in items]

        s_full, r_full = self.scheduler.replay_microbatches(
            self.scheduler.initial_state("BL07-DCM", optics_version=2),
            (full_fold,),
        )
        s_micro, r_micro = self.scheduler.replay_microbatches(
            self.scheduler.initial_state("BL07-DCM", optics_version=2),
            micro_folds,
        )

        # Clipping runs once after exact microbatch accumulation so offsets match bit-for-bit.
        self.assertTrue(r_full.was_clipped)
        self.assertEqual(s_full.pitch_offset_urad, s_micro.pitch_offset_urad)
        self.assertEqual(s_full.roll_offset_urad, s_micro.roll_offset_urad)
        self.assertEqual(r_full.clipped_grad_norm, r_micro.clipped_grad_norm)

        # Mismatched optics version must be rejected immediately.
        with self.assertRaises(OpticsVersionMismatchError):
            self.scheduler.accumulate_folded(
                s_full,
                full_fold,
                incoming_optics_version=2,
            )

    def test_l2_clipping_bounds_norm_and_preserves_direction(self) -> None:
        cp, cr, raw_n, clip_n, clipped = clip_gradient_l2(3.0, 4.0, 1.0)
        self.assertTrue(clipped)
        self.assertAlmostEqual(raw_n, 5.0, places=12)
        self.assertAlmostEqual(clip_n, 1.0, places=12)
        self.assertAlmostEqual(cp, 0.6, places=12)
        self.assertAlmostEqual(cr, 0.8, places=12)

        # Zero gradient must never divide by zero or produce NaN.
        zp, zr, zn, zcn, zc = clip_gradient_l2(0.0, 0.0, 1.0)
        self.assertFalse(zc)
        self.assertEqual((zp, zr, zn, zcn), (0.0, 0.0, 0.0, 0.0))

    def test_injection_decay_schedule_is_monotonic_with_floor(self) -> None:
        cfg = PiezoStepConfig(base_lr=0.5, decay_rate=0.25, min_lr=0.1)
        lrs = [compute_injection_decay_lr(step, cfg) for step in range(40)]
        for prev, curr in zip(lrs, lrs[1:]):
            self.assertGreaterEqual(prev, curr)
        self.assertEqual(lrs[-1], 0.1)

    def test_reset_for_version_discards_stale_microbatch_buffer(self) -> None:
        state = self.scheduler.initial_state("BL07-DCM", optics_version=1)
        buffered = self.scheduler.accumulate_scalars(
            state,
            pitch_sum=10.0,
            roll_sum=-5.0,
            weight_sum=2.0,
            frame_count=2,
            incoming_optics_version=1,
        )
        self.assertEqual(buffered.accum_frames, 2)

        reset = self.scheduler.reset_for_version(
            buffered,
            new_optics_version=4,
            restored_pitch_urad=0.12,
            restored_roll_urad=-0.03,
            step_index=1,
        )
        self.assertEqual(reset.optics_version, 4)
        self.assertEqual(reset.accum_frames, 0)
        self.assertEqual(reset.mean_grad_pitch, 0.0)
        self.assertAlmostEqual(reset.pitch_offset_urad, 0.12, places=12)

        with self.assertRaises(OpticsVersionMismatchError):
            self.scheduler.reset_for_version(
                reset,
                new_optics_version=4,
                restored_pitch_urad=0.0,
                restored_roll_urad=0.0,
            )

    def test_momentum_step_and_empty_accumulation_noop(self) -> None:
        sched = PiezoGradientScheduler(
            PiezoStepConfig(base_lr=0.2, decay_rate=0.0, max_grad_norm=5.0, momentum_beta=0.5)
        )
        s0 = sched.initial_state("BL07-DCM", optics_version=0)
        s0_same = sched.accumulate_scalars(
            s0,
            pitch_sum=0.0,
            roll_sum=0.0,
            weight_sum=0.0,
            frame_count=0,
            incoming_optics_version=0,
        )
        self.assertEqual(s0_same.accum_frames, 0)

        s1 = sched.accumulate_scalars(
            s0,
            pitch_sum=1.0,
            roll_sum=0.0,
            weight_sum=1.0,
            frame_count=1,
            incoming_optics_version=0,
        )
        s2, rec = sched.apply_step(s1, expected_optics_version=0)
        self.assertAlmostEqual(rec.delta_pitch_urad, -0.2, places=12)
        self.assertAlmostEqual(s2.velocity_pitch, 1.0, places=12)

    def test_invalid_clip_and_beamline_mismatch_raise(self) -> None:
        with self.assertRaises(ValueError):
            clip_gradient_l2(math.nan, 0.0, 1.0)
        with self.assertRaises(ValueError):
            clip_gradient_l2(1.0, 0.0, 0.0)

        s0 = self.scheduler.initial_state("BL07-DCM", optics_version=0)
        wrong = self.reducer.fold_items(
            "BL14-ID",
            (WeightedGradientItem("f1", "DCM-A", 0.1, 0.1, 1.0),),
        )
        with self.assertRaises(ValueError):
            self.scheduler.accumulate_folded(s0, wrong, incoming_optics_version=0)


if __name__ == "__main__":
    unittest.main()
