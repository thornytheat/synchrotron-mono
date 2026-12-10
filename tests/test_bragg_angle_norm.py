"""Tests for synchrotron_mono.bragg_angle_norm."""

from __future__ import annotations

import math
import unittest

from synchrotron_mono.beamline_packets import CrystalTelemetryFrame
from synchrotron_mono.bragg_angle_norm import (
    BraggMomentAligner,
    BraggNormConfig,
    compute_channel_moment,
    merge_channel_moments,
    stable_flux_confidences,
)


def _sample(
    frame_id: str,
    bragg_urad: float,
    ln2: float = 18.4,
    heat: float = 312.0,
    flux: float = 12.5,
) -> CrystalTelemetryFrame:
    return CrystalTelemetryFrame(
        frame_id=frame_id,
        beamline_id="BL07-DCM",
        mirror_key="DCM-A",
        ring_cycle_ns=1000,
        bragg_urad=bragg_urad,
        ln2_flow_lpm=ln2,
        heat_load_w=heat,
        photon_flux_log=flux,
        grad_pitch=0.01,
        grad_roll=-0.01,
    )


class TestBraggAngleNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.aligner = BraggMomentAligner()

    def test_large_offset_cancellation_and_zero_variance_guard(self) -> None:
        # 1e9 baseline with small 1.0/2.0/3.0 variations would collapse in naive E[X^2]-E[X]^2.
        offset = 1e9
        vals = [offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0]
        moment = compute_channel_moment("bragg_urad", vals)
        self.assertAlmostEqual(moment.variance(), 1.25, places=12)
        self.assertAlmostEqual(moment.mean, offset + 2.5, places=6)

        # Constant channel must return zero z-scores and list channel as zero variance.
        const_frames = (
            _sample("c1", 142500.0, ln2=18.4, heat=310.0),
            _sample("c2", 142500.0, ln2=18.4, heat=310.0),
            _sample("c3", 142500.0, ln2=18.4, heat=310.0),
        )
        report = self.aligner.align_frames("BL07-DCM", const_frames)
        self.assertIn("bragg_urad", report.zero_variance_channels)
        for item in report.normalized_frames:
            self.assertEqual(item.z_bragg, 0.0)
            self.assertTrue(math.isfinite(item.effective_weight))

    def test_empty_beam_guard_returns_safe_report(self) -> None:
        report = self.aligner.align_frames("BL07-DCM", ())
        self.assertTrue(report.empty_beam)
        self.assertEqual(report.active_count, 0)
        self.assertEqual(report.normalized_frames, ())
        self.assertEqual(report.bragg_moment.mean, 0.0)
        self.assertEqual(report.bragg_moment.variance(), 0.0)

    def test_partition_merge_matches_full_shifted_moments(self) -> None:
        offset = 5e8
        data = [offset + i * 0.125 for i in range(24)]
        full = compute_channel_moment("bragg_urad", data)
        merged = self.aligner.merge_channel_partitions(
            "bragg_urad",
            (data[:5], data[5:13], data[13:19], data[19:]),
        )
        self.assertEqual(merged.count, full.count)
        self.assertAlmostEqual(merged.mean, full.mean, places=9)
        self.assertAlmostEqual(merged.variance(), full.variance(), places=12)

    def test_extreme_flux_spike_and_underflow_confidence_scaling(self) -> None:
        high_weights, high_anchor = stable_flux_confidences([950.0, 951.0, 952.0])
        self.assertAlmostEqual(sum(high_weights), 1.0, places=12)
        self.assertEqual(high_anchor, 952.0)
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in high_weights))

        low_weights, low_anchor = stable_flux_confidences([-950.0, -951.0, -952.0])
        self.assertAlmostEqual(sum(low_weights), 1.0, places=12)
        self.assertEqual(low_anchor, -950.0)
        # Shift invariance: translating all log fluxes by constant yields identical confidences.
        for hi, lo in zip(high_weights, reversed(low_weights)):
            self.assertAlmostEqual(hi, lo, places=12)

    def test_align_frames_standardizes_bragg_and_penalizes_thermal_excursion(self) -> None:
        frames = (
            _sample("f1", 142500.0, ln2=18.4, heat=310.0, flux=12.5),
            _sample("f2", 142500.2, ln2=18.4, heat=310.0, flux=12.5),
            _sample("f3", 142500.4, ln2=15.0, heat=410.0, flux=12.5),
        )
        report = self.aligner.align_frames("BL07-DCM", frames)
        self.assertFalse(report.empty_beam)
        self.assertEqual(len(report.normalized_frames), 3)
        # Frame f3 suffers heat excursion so its effective weight is lower than f1/f2.
        self.assertLess(
            report.normalized_frames[2].effective_weight,
            report.normalized_frames[0].effective_weight,
        )

    def test_merge_mismatched_channels_raises_and_ddof_supported(self) -> None:
        m1 = compute_channel_moment("bragg_urad", [1.0, 2.0])
        m2 = compute_channel_moment("heat_load_w", [3.0, 4.0])
        with self.assertRaises(ValueError):
            merge_channel_moments(m1, m2)
        aligner_unbiased = BraggMomentAligner(BraggNormConfig(ddof=1))
        self.assertAlmostEqual(m1.variance(ddof=1), 0.5, places=12)
        self.assertEqual(aligner_unbiased.config.ddof, 1)


if __name__ == "__main__":
    unittest.main()
