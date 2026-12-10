"""Tests for synchrotron_mono.photon_drift_fence."""

from __future__ import annotations

import math
import unittest

from synchrotron_mono.beamline_packets import CrystalTelemetryFrame
from synchrotron_mono.photon_drift_fence import (
    DriftFenceConfig,
    PhotonDriftFenceService,
    StaleOpticsVersionError,
    normalize_extreme_log_weights,
)


def _mirror_frame(
    frame_id: str,
    mirror_key: str,
    *,
    flux: float = 12.5,
    grad_pitch: float = 0.04,
    grad_roll: float = -0.01,
    optics_version: int = 0,
) -> CrystalTelemetryFrame:
    return CrystalTelemetryFrame(
        frame_id=frame_id,
        beamline_id="BL07-DCM",
        mirror_key=mirror_key,
        ring_cycle_ns=1000,
        bragg_urad=142500.0,
        ln2_flow_lpm=18.4,
        heat_load_w=310.0,
        photon_flux_log=flux,
        grad_pitch=grad_pitch,
        grad_roll=grad_roll,
        optics_version=optics_version,
    )


class TestPhotonDriftFence(unittest.TestCase):
    def setUp(self) -> None:
        self.fence = PhotonDriftFenceService()

    def test_extreme_flux_normalization_no_overflow_or_underflow(self) -> None:
        huge = {"DCM-A": 980.0, "DCM-B": 981.0, "VFM-A": 979.0}
        w_huge, anchor_huge = normalize_extreme_log_weights(huge)
        self.assertEqual(anchor_huge, 981.0)
        self.assertAlmostEqual(sum(w_huge.values()), 1.0, places=12)
        self.assertTrue(all(math.isfinite(v) and v > 0.0 for v in w_huge.values()))

        tiny = {"DCM-A": -980.0, "DCM-B": -979.0, "VFM-A": -981.0}
        w_tiny, anchor_tiny = normalize_extreme_log_weights(tiny)
        self.assertEqual(anchor_tiny, -979.0)
        self.assertAlmostEqual(sum(w_tiny.values()), 1.0, places=12)
        for key in huge:
            self.assertAlmostEqual(w_huge[key], w_tiny[key], places=12)

    def test_ring_dump_flux_collapse_quarantines_mirror(self) -> None:
        frames = (
            _mirror_frame("f1", "DCM-A", flux=12.5, grad_pitch=0.04),
            _mirror_frame("f2", "DCM-B", flux=12.4, grad_pitch=0.042),
            _mirror_frame("f3", "VFM-A", flux=12.6, grad_pitch=0.039),
            _mirror_frame("f4", "HFM-DUMP", flux=1.5, grad_pitch=0.041),
        )
        decision = self.fence.evaluate_mirrors("BL07-DCM", frames)
        self.assertIn("HFM-DUMP", decision.quarantined_mirrors)
        self.assertNotIn("HFM-DUMP", decision.accepted_weights)
        self.assertAlmostEqual(sum(decision.accepted_weights.values()), 1.0, places=12)

    def test_glitch_gradient_outlier_quarantined_and_mild_outlier_attenuated(self) -> None:
        frames = (
            _mirror_frame("f1", "DCM-A", grad_pitch=0.040, grad_roll=-0.010),
            _mirror_frame("f2", "DCM-B", grad_pitch=0.042, grad_roll=-0.011),
            _mirror_frame("f3", "VFM-A", grad_pitch=0.038, grad_roll=-0.009),
            _mirror_frame("f4", "HFM-B", grad_pitch=0.041, grad_roll=-0.010),
            _mirror_frame("f5", "CRYSTAL-GLITCH", grad_pitch=25.0, grad_roll=-18.0),
        )
        decision = self.fence.evaluate_mirrors("BL07-DCM", frames)
        self.assertIn("CRYSTAL-GLITCH", decision.quarantined_mirrors)
        self.assertNotIn("f5", decision.accepted_frame_ids)

        # Mild outlier should be attenuated rather than quarantined.
        mild_fence = PhotonDriftFenceService(
            DriftFenceConfig(attenuation_mad_z=2.0, quarantine_mad_z=10.0)
        )
        mild_frames = (
            _mirror_frame("m1", "DCM-A", grad_pitch=0.040),
            _mirror_frame("m2", "DCM-B", grad_pitch=0.042),
            _mirror_frame("m3", "VFM-A", grad_pitch=0.038),
            _mirror_frame("m4", "HFM-B", grad_pitch=0.041),
            _mirror_frame("m5", "CRYSTAL-DRIFT", grad_pitch=0.050),
        )
        mild_decision = mild_fence.evaluate_mirrors("BL07-DCM", mild_frames)
        self.assertIn("CRYSTAL-DRIFT", mild_decision.attenuated_mirrors)
        self.assertNotIn("CRYSTAL-DRIFT", mild_decision.quarantined_mirrors)

    def test_stale_optics_version_filtering_and_strict_rejection(self) -> None:
        frames = (
            _mirror_frame("old", "DCM-A", optics_version=1),
            _mirror_frame("cur", "DCM-B", optics_version=3),
        )
        decision = self.fence.evaluate_mirrors(
            "BL07-DCM",
            frames,
            expected_optics_version=3,
            strict_version=False,
        )
        self.assertEqual(decision.rejected_stale_count, 1)
        self.assertEqual(decision.accepted_frame_ids, ("cur",))

        with self.assertRaises(StaleOpticsVersionError):
            self.fence.evaluate_mirrors(
                "BL07-DCM",
                frames,
                expected_optics_version=3,
                strict_version=True,
            )

    def test_empty_input_and_invalid_temperature(self) -> None:
        decision = self.fence.evaluate_mirrors("BL07-DCM", ())
        self.assertEqual(decision.accepted_weights, {})
        self.assertEqual(decision.assessments, ())

        with self.assertRaises(ValueError):
            normalize_extreme_log_weights({"DCM-A": 1.0}, temperature=0.0)

    def test_assessment_serialization_contains_expected_fields(self) -> None:
        frames = (
            _mirror_frame("f1", "DCM-A"),
            _mirror_frame("f2", "DCM-B"),
        )
        decision = self.fence.evaluate_mirrors("BL07-DCM", frames)
        serialized = [item.to_dict() for item in decision.assessments]
        self.assertEqual(len(serialized), 2)
        self.assertEqual(serialized[0]["mirror_key"], "DCM-A")
        self.assertEqual(serialized[0]["reason"], "healthy")


if __name__ == "__main__":
    unittest.main()
