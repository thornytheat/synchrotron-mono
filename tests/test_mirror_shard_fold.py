"""Tests for synchrotron_mono.mirror_shard_fold."""

from __future__ import annotations

import random
import unittest

from synchrotron_mono.beamline_packets import CrystalTelemetryFrame
from synchrotron_mono.mirror_shard_fold import (
    CompensatedPair,
    MirrorShardReducer,
    WeightedGradientItem,
    error_free_sum,
    fold_pair_value,
    merge_compensated_pairs,
    negate_compensated_pair,
)


def _frame(frame_id: str, mirror_key: str, pitch: float, roll: float) -> CrystalTelemetryFrame:
    return CrystalTelemetryFrame(
        frame_id=frame_id,
        beamline_id="BL07-DCM",
        mirror_key=mirror_key,
        ring_cycle_ns=1000,
        bragg_urad=142500.0,
        ln2_flow_lpm=18.4,
        heat_load_w=310.0,
        photon_flux_log=12.4,
        grad_pitch=pitch,
        grad_roll=roll,
    )


class TestMirrorShardFold(unittest.TestCase):
    def setUp(self) -> None:
        self.reducer = MirrorShardReducer()

    def test_exact_parity_across_schedules_and_extreme_cancellation(self) -> None:
        # Adversarial cancellation sequence that fails naive float addition.
        adversarial = (
            _frame("a1", "DCM-A", 1e16, -1e16),
            _frame("a2", "DCM-A", 1.0, 2.0),
            _frame("a3", "DCM-A", -1e16, 1e16),
            _frame("a4", "DCM-B", 0.25, -0.75),
            _frame("a5", "VFM-A", 1e-7, 2e-7),
            _frame("a6", "HFM-B", 0.75, 0.75),
        )
        weights = {"DCM-A": 0.4, "DCM-B": 0.2, "VFM-A": 0.2, "HFM-B": 0.2}

        full = self.reducer.fold_frames("BL07-DCM", adversarial, weights)
        single = self.reducer.merge_results(
            "BL07-DCM",
            [self.reducer.fold_frames("BL07-DCM", (f,), weights) for f in adversarial],
        )
        shuffled_list = list(adversarial)
        random.Random(42).shuffle(shuffled_list)
        micro = self.reducer.merge_results(
            "BL07-DCM",
            [
                self.reducer.fold_frames("BL07-DCM", shuffled_list[i : i + 2], weights)
                for i in range(0, len(shuffled_list), 2)
            ],
        )

        self.assertEqual(full.canonical_digest, single.canonical_digest)
        self.assertEqual(full.canonical_digest, micro.canonical_digest)
        self.assertEqual(full.weighted_pitch_mean, single.weighted_pitch_mean)
        self.assertEqual(full.weighted_pitch_mean, micro.weighted_pitch_mean)
        self.assertEqual(full.weighted_roll_mean, micro.weighted_roll_mean)

    def test_error_free_sum_and_pair_associativity(self) -> None:
        s, err = error_free_sum(1e16, 1.0)
        self.assertEqual(s, 1e16)
        self.assertEqual(err, 1.0)

        values = [1e16, 1.0, 1e-8, -1e16, 3.0, -1e-8]
        p_forward = CompensatedPair()
        for v in values:
            p_forward = fold_pair_value(p_forward, v)

        p_reverse = CompensatedPair()
        for v in reversed(values):
            p_reverse = fold_pair_value(p_reverse, v)

        self.assertEqual(p_forward.total, 4.0)
        self.assertEqual(p_reverse.total, 4.0)

    def test_retraction_cancels_to_exact_zero_residual(self) -> None:
        batch_a = (
            _frame("f1", "DCM-A", 1e16, -5e15),
            _frame("f2", "DCM-A", 0.125, 0.25),
        )
        batch_b = (
            _frame("f3", "DCM-A", -1e16, 5e15),
            _frame("f4", "DCM-B", 0.5, -0.25),
        )
        fa = self.reducer.fold_frames("BL07-DCM", batch_a)
        fb = self.reducer.fold_frames("BL07-DCM", batch_b)
        combined = self.reducer.merge_results("BL07-DCM", (fa, fb))
        after_retract = self.reducer.retract_result(combined, fa)

        self.assertEqual(after_retract.pitch_total.total, fb.pitch_total.total)
        self.assertEqual(after_retract.roll_total.total, fb.roll_total.total)
        self.assertEqual(after_retract.canonical_digest, fb.canonical_digest)

    def test_negate_and_merge_compensated_pair_cancels_exactly(self) -> None:
        pair = CompensatedPair()
        for val in (1e15, 0.3, 1e-9, -1e15):
            pair = fold_pair_value(pair, val)
        cancelled = merge_compensated_pairs(pair, negate_compensated_pair(pair))
        self.assertEqual(cancelled.total, 0.0)

    def test_sorted_mirror_buckets_and_zero_weight_skip(self) -> None:
        items = (
            WeightedGradientItem("f2", "VFM-A", 0.2, 0.1, 1.0),
            WeightedGradientItem("f1", "DCM-A", 0.4, -0.2, 2.0),
            WeightedGradientItem("f0", "HFM-B", 99.0, 99.0, 0.0),
        )
        res = self.reducer.fold_items("BL07-DCM", items)
        self.assertEqual([b.mirror_key for b in res.mirror_buckets], ["DCM-A", "VFM-A"])
        self.assertEqual(res.total_active, 2)
        self.assertAlmostEqual(res.weighted_pitch_mean, (0.8 + 0.2) / 3.0, places=12)

    def test_negative_weight_and_non_finite_value_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.reducer.fold_items(
                "BL07-DCM",
                (WeightedGradientItem("bad", "DCM-A", 0.1, 0.1, -1.0),),
            )
        with self.assertRaises(ValueError):
            fold_pair_value(CompensatedPair(), float("inf"))


if __name__ == "__main__":
    unittest.main()
