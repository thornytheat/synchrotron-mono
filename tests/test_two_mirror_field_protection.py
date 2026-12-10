"""Regression tests: two-mirror DCM field faults must be detected and isolated.

Covers the brief's core failure mode: with only DCM-A/DCM-B online, ring
beam-current/flux collapse, LN2 flow cutoff, and heat-load surge were missed
by the old ``len(mirror_keys) >= 3`` MAD gate, letting the abnormal mirror
skew the shard-folded piezo bias.
"""

from __future__ import annotations

import unittest

from synchrotron_mono.beamline_packets import CrystalTelemetryFrame, PacketSliceRequest
from synchrotron_mono.photon_drift_fence import (
    DriftFenceConfig,
    PhotonDriftFenceService,
    ProtectionScope,
)
from synchrotron_mono.pipeline import MonochromatorPipeline


def _frame(
    frame_id: str,
    mirror_key: str,
    *,
    beamline_id: str = "BL07-DCM",
    ring_cycle_ns: int = 1_700_000_100_000,
    bragg_urad: float = 142500.1,
    ln2_flow_lpm: float = 18.4,
    heat_load_w: float = 315.0,
    photon_flux_log: float = 12.5,
    grad_pitch: float = 0.04,
    grad_roll: float = -0.01,
    optics_version: int = 0,
    ring_current_ma: float | None = None,
) -> CrystalTelemetryFrame:
    return CrystalTelemetryFrame(
        frame_id=frame_id,
        beamline_id=beamline_id,
        mirror_key=mirror_key,
        ring_cycle_ns=ring_cycle_ns,
        bragg_urad=bragg_urad,
        ln2_flow_lpm=ln2_flow_lpm,
        heat_load_w=heat_load_w,
        photon_flux_log=photon_flux_log,
        grad_pitch=grad_pitch,
        grad_roll=grad_roll,
        optics_version=optics_version,
        ring_current_ma=ring_current_ma,
    )


class TestTwoMirrorFieldDetection(unittest.TestCase):
    def setUp(self) -> None:
        self.fence = PhotonDriftFenceService()

    def test_healthy_two_mirrors_remain_healthy_without_alarms(self) -> None:
        frames = (
            _frame("a1", "DCM-A", grad_pitch=0.040, grad_roll=-0.010),
            _frame("b1", "DCM-B", grad_pitch=0.042, grad_roll=-0.011),
        )
        decision = self.fence.evaluate_mirrors("BL07-DCM", frames)
        self.assertEqual(decision.quarantined_mirrors, ())
        self.assertEqual(decision.field_alarms, ())
        self.assertEqual(decision.protection_scope, ProtectionScope.UNRESOLVED)
        self.assertEqual({a.reason for a in decision.assessments}, {"healthy"})
        self.assertAlmostEqual(sum(decision.accepted_weights.values()), 1.0, places=12)

    def test_ring_flux_collapse_on_one_of_two_mirrors_is_quarantined(self) -> None:
        frames = (
            _frame("a1", "DCM-A", photon_flux_log=12.5),
            _frame("b1", "DCM-B", photon_flux_log=1.8, grad_pitch=0.05),
        )
        decision = self.fence.evaluate_mirrors("BL07-DCM", frames)
        self.assertEqual(decision.quarantined_mirrors, ("DCM-B",))
        self.assertNotIn("b1", decision.accepted_frame_ids)
        self.assertEqual(set(decision.accepted_weights), {"DCM-A"})
        self.assertAlmostEqual(decision.accepted_weights["DCM-A"], 1.0, places=12)
        self.assertEqual(decision.protection_scope, ProtectionScope.MIRROR_LOCAL)
        channels = {ch for a in decision.assessments for ch in a.anomaly_channels}
        self.assertIn("photon_flux_log", channels)

    def test_ln2_cutoff_on_one_of_two_mirrors_is_quarantined(self) -> None:
        frames = (
            _frame("a1", "DCM-A", ln2_flow_lpm=18.4),
            _frame(
                "b1", "DCM-B", ln2_flow_lpm=0.4, heat_load_w=880.0,
                photon_flux_log=3.1, grad_pitch=30.0, grad_roll=-22.0,
            ),
        )
        decision = self.fence.evaluate_mirrors("BL07-DCM", frames)
        self.assertEqual(decision.quarantined_mirrors, ("DCM-B",))
        bad = next(a for a in decision.assessments if a.mirror_key == "DCM-B")
        self.assertTrue(bad.quarantined)
        self.assertIn("ln2_flow_lpm", bad.anomaly_channels)
        self.assertTrue(any(alarm.kind == "ln2_flow_cutoff" for alarm in decision.field_alarms))
        # The healthy mirror keeps full normalized weight.
        self.assertAlmostEqual(decision.accepted_weights["DCM-A"], 1.0, places=12)

    def test_heat_surge_on_one_of_two_mirrors_is_quarantined(self) -> None:
        frames = (
            _frame("a1", "DCM-A", heat_load_w=315.0),
            _frame(
                "b1", "DCM-B", heat_load_w=1180.0, ln2_flow_lpm=18.0,
                photon_flux_log=8.0, grad_pitch=12.0, grad_roll=9.0,
            ),
        )
        decision = self.fence.evaluate_mirrors("BL07-DCM", frames)
        self.assertEqual(decision.quarantined_mirrors, ("DCM-B",))
        bad = next(a for a in decision.assessments if a.mirror_key == "DCM-B")
        self.assertIn("heat_load_w", bad.anomaly_channels)
        self.assertTrue(any(alarm.kind == "heat_load_surge" for alarm in decision.field_alarms))

    def test_intermittent_ln2_cutoff_within_bucket_is_detected_via_extremum(self) -> None:
        # DCM-B bucket contains one true cutoff frame amid nominal flow.
        frames = (
            _frame("a1", "DCM-A", ring_cycle_ns=1000, ln2_flow_lpm=18.4),
            _frame("b1", "DCM-B", ring_cycle_ns=1000, ln2_flow_lpm=18.3),
            _frame("b2", "DCM-B", ring_cycle_ns=2000, ln2_flow_lpm=0.0),
            _frame("b3", "DCM-B", ring_cycle_ns=3000, ln2_flow_lpm=18.5),
        )
        decision = self.fence.evaluate_mirrors("BL07-DCM", frames)
        self.assertIn("DCM-B", decision.quarantined_mirrors)
        self.assertNotIn("b2", decision.accepted_frame_ids)

    def test_optional_ring_current_drop_channel_is_detected(self) -> None:
        frames = (
            _frame("a1", "DCM-A", ring_current_ma=320.0),
            _frame("b1", "DCM-B", ring_current_ma=120.0),
        )
        decision = self.fence.evaluate_mirrors("BL07-DCM", frames)
        self.assertEqual(decision.quarantined_mirrors, ("DCM-B",))
        self.assertTrue(
            any(alarm.kind == "ring_current_drop" for alarm in decision.field_alarms)
        )

    def test_pure_gradient_glitch_with_two_mirrors_is_quarantined(self) -> None:
        frames = (
            _frame("a1", "DCM-A", grad_pitch=0.04, grad_roll=-0.01),
            _frame("b1", "DCM-B", grad_pitch=25.0, grad_roll=-18.0),
        )
        decision = self.fence.evaluate_mirrors("BL07-DCM", frames)
        self.assertEqual(decision.quarantined_mirrors, ("DCM-B",))
        self.assertNotIn("b1", decision.accepted_frame_ids)

    def test_detection_can_be_disabled(self) -> None:
        fence = PhotonDriftFenceService(DriftFenceConfig(field_detection_enabled=False))
        frames = (
            _frame("a1", "DCM-A"),
            _frame("b1", "DCM-B", ln2_flow_lpm=0.1, heat_load_w=999.0, photon_flux_log=1.0),
        )
        decision = fence.evaluate_mirrors("BL07-DCM", frames)
        self.assertEqual(decision.quarantined_mirrors, ())


class TestTwoMirrorPipelineSurvivorParity(unittest.TestCase):
    """End-to-end: isolating the bad mirror must leave survivor results bit-identical."""

    def _commit(self, frames, batch_key, microbatch_size=4):
        pipe = MonochromatorPipeline(db_path=":memory:")
        try:
            result = pipe.commit_batch(
                PacketSliceRequest("BL07-DCM", batch_key, 1_700_000_200_000, tuple(frames), 0),
                microbatch_size=microbatch_size,
            )
            return pipe, result
        except Exception:
            pipe.close()
            raise

    def _assert_matches_clean_survivor(self, fault_frames, clean_frames, name):
        bad_pipe, bad = self._commit(fault_frames, f"fault-{name}")
        clean_pipe, clean = self._commit(clean_frames, f"clean-{name}")
        try:
            self.assertEqual(bad["quarantined_mirrors"], ["DCM-B"], msg=name)
            self.assertEqual(bad["protection_scope"], ProtectionScope.MIRROR_LOCAL, msg=name)
            self.assertEqual(bad["active_frames"], len(clean_frames), msg=name)
            self.assertEqual(
                bad["step_receipt"]["new_pitch_offset_urad"],
                clean["step_receipt"]["new_pitch_offset_urad"],
                msg=f"{name}: pitch offset shifted",
            )
            self.assertEqual(
                bad["step_receipt"]["new_roll_offset_urad"],
                clean["step_receipt"]["new_roll_offset_urad"],
                msg=f"{name}: roll offset shifted",
            )
            self.assertEqual(bad["canonical_digest"], clean["canonical_digest"], msg=name)
        finally:
            bad_pipe.close()
            clean_pipe.close()

    def test_ln2_cutoff_survivor_result_not_shifted(self) -> None:
        good = _frame("l-a", "DCM-A")
        bad = _frame(
            "l-b", "DCM-B", ln2_flow_lpm=0.4, heat_load_w=880.0,
            photon_flux_log=3.1, grad_pitch=30.0, grad_roll=-22.0,
        )
        self._assert_matches_clean_survivor((good, bad), (good,), "ln2")

    def test_heat_surge_survivor_result_not_shifted(self) -> None:
        good = _frame("h-a", "DCM-A")
        bad = _frame(
            "h-b", "DCM-B", heat_load_w=1180.0, photon_flux_log=8.0,
            grad_pitch=12.0, grad_roll=9.0,
        )
        self._assert_matches_clean_survivor((good, bad), (good,), "heat")

    def test_ring_flux_drop_survivor_result_not_shifted(self) -> None:
        good = _frame("g-a", "DCM-A")
        bad = _frame("g-b", "DCM-B", photon_flux_log=1.8, grad_pitch=0.05)
        self._assert_matches_clean_survivor((good, bad), (good,), "flux")

    def test_sharded_and_whole_fault_commit_share_digest(self) -> None:
        frames = (
            _frame("a1", "DCM-A", ring_cycle_ns=1000, grad_pitch=0.040),
            _frame("a2", "DCM-A", ring_cycle_ns=2000, grad_pitch=0.041),
            _frame("a3", "DCM-A", ring_cycle_ns=3000, grad_pitch=0.039),
            _frame("b1", "DCM-B", ring_cycle_ns=4000, ln2_flow_lpm=0.2,
                   heat_load_w=950.0, photon_flux_log=2.0, grad_pitch=40.0, grad_roll=-30.0),
        )
        whole_pipe = MonochromatorPipeline(":memory:")
        shard_pipe = MonochromatorPipeline(":memory:")
        try:
            whole = whole_pipe.commit_batch(
                PacketSliceRequest("BL07-DCM", "fault-whole", 10_000, frames, 0),
                microbatch_size=100,
            )
            sharded = shard_pipe.commit_batch(
                PacketSliceRequest("BL07-DCM", "fault-shard", 10_000, frames, 0),
                microbatch_size=1,
            )
            self.assertEqual(whole["canonical_digest"], sharded["canonical_digest"])
            self.assertEqual(
                whole["step_receipt"]["new_pitch_offset_urad"],
                sharded["step_receipt"]["new_pitch_offset_urad"],
            )
        finally:
            whole_pipe.close()
            shard_pipe.close()


if __name__ == "__main__":
    unittest.main()
