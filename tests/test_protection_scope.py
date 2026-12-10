"""Tests for field-condition profiles and protection-scope arbitration.

Fixed thresholds are sensitive but cross-beamline false-alarm prone because
beamlines run different nominal envelopes.  The arbiter must localize a
single-mirror fault, recognize beamline-wide common cause, and corroborate a
shared storage-ring event across beamlines while keeping registry state bounded.
"""

from __future__ import annotations

import unittest

from synchrotron_mono.photon_drift_fence import (
    ChannelBaseline,
    FieldAnomaly,
    FieldConditionProfile,
    FieldConditionRegistry,
    PhotonDriftFenceService,
    ProtectionScope,
    ProtectionScopeArbiter,
)


def _anomaly(
    beamline: str,
    mirror: str,
    channel: str = "ln2_flow_lpm",
    kind: str = "ln2_flow_cutoff",
    *,
    cycle: int | None = 1_700_000_100_000,
    ring: str = "RING-DEFAULT",
    severity: str = "critical",
    observed: float = 0.4,
    reference: float = 18.4,
) -> FieldAnomaly:
    return FieldAnomaly(
        beamline_id=beamline, mirror_key=mirror, channel=channel, kind=kind,
        observed=observed, reference=reference, ratio=observed / reference if reference else 0.0,
        severity=severity, rule="test-rule", ring_cycle_ns=cycle, ring_id=ring,
    )


class TestProtectionScopeArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self.arbiter = ProtectionScopeArbiter(FieldConditionRegistry(correlation_cycles_ns=2_000_000))

    def test_single_mirror_signature_is_mirror_local_and_quarantined(self) -> None:
        decision = self.arbiter.adjudicate(
            "BL07-DCM",
            [_anomaly("BL07-DCM", "DCM-B")],
            mirror_keys=("DCM-A", "DCM-B"),
            ring_cycle_ns=1_700_000_100_000,
        )
        self.assertEqual(decision.scope, ProtectionScope.MIRROR_LOCAL)
        self.assertEqual(decision.quarantine_mirrors, ("DCM-B",))
        self.assertTrue(all(a.scope == ProtectionScope.MIRROR_LOCAL for a in decision.alarms))

    def test_all_mirrors_sharing_signature_is_beamline_local_no_quarantine(self) -> None:
        anomalies = [
            _anomaly("BL07-DCM", "DCM-A", channel="photon_flux_log",
                     kind="ring_dump_flux_collapse", observed=2.0, reference=12.5),
            _anomaly("BL07-DCM", "DCM-B", channel="photon_flux_log",
                     kind="ring_dump_flux_collapse", observed=1.8, reference=12.5),
        ]
        decision = self.arbiter.adjudicate(
            "BL07-DCM", anomalies, mirror_keys=("DCM-A", "DCM-B"),
            ring_cycle_ns=1_700_000_100_000,
        )
        self.assertEqual(decision.scope, ProtectionScope.BEAMLINE_LOCAL)
        self.assertEqual(decision.quarantine_mirrors, ())

    def test_correlated_signature_on_another_beamline_is_ring_shared(self) -> None:
        registry = FieldConditionRegistry(correlation_cycles_ns=2_000_000)
        arbiter = ProtectionScopeArbiter(registry)
        bl07_event = _anomaly(
            "BL07-DCM", "DCM-A", channel="photon_flux_log",
            kind="ring_dump_flux_collapse", cycle=1_700_000_100_000,
            observed=2.0, reference=12.5,
        )
        registry.record_anomalies([bl07_event])
        bl14_event = _anomaly(
            "BL14-ID", "DCM-A", channel="photon_flux_log",
            kind="ring_dump_flux_collapse", cycle=1_700_000_100_500,
            observed=2.2, reference=14.1,
        )
        decision = arbiter.adjudicate(
            "BL14-ID", [bl14_event], mirror_keys=("DCM-A", "DCM-B"),
            ring_cycle_ns=1_700_000_100_500,
        )
        self.assertEqual(decision.scope, ProtectionScope.RING_SHARED)
        self.assertTrue(decision.cross_beamline_correlated)
        self.assertEqual(decision.quarantine_mirrors, ())

    def test_correlation_respects_cycle_window_and_ring_id(self) -> None:
        registry = FieldConditionRegistry(correlation_cycles_ns=1_000)
        registry.record_anomalies([
            _anomaly("BL07-DCM", "DCM-A", channel="photon_flux_log",
                     kind="ring_dump_flux_collapse", cycle=0),
        ])
        far = _anomaly("BL14-ID", "DCM-A", channel="photon_flux_log",
                       kind="ring_dump_flux_collapse", cycle=9_999_999)
        peers = registry.correlated_peer_events(far)
        self.assertEqual(peers, ())
        other_ring = _anomaly("BL14-ID", "DCM-A", channel="photon_flux_log",
                              kind="ring_dump_flux_collapse", cycle=500, ring="RING-OTHER")
        peers_other = registry.correlated_peer_events(other_ring)
        self.assertEqual(peers_other, ())

    def test_mixed_local_and_shared_channels_isolates_only_local_mirror(self) -> None:
        anomalies = [
            # Ring-wide flux collapse on both mirrors.
            _anomaly("BL07-DCM", "DCM-A", channel="photon_flux_log",
                     kind="ring_dump_flux_collapse", observed=2.0, reference=12.5),
            _anomaly("BL07-DCM", "DCM-B", channel="photon_flux_log",
                     kind="ring_dump_flux_collapse", observed=1.9, reference=12.5),
            # DCM-B additionally suffers a local LN2 cutoff.
            _anomaly("BL07-DCM", "DCM-B", channel="ln2_flow_lpm",
                     kind="ln2_flow_cutoff", observed=0.2, reference=18.4),
        ]
        decision = self.arbiter.adjudicate(
            "BL07-DCM", anomalies, mirror_keys=("DCM-A", "DCM-B"),
            ring_cycle_ns=1_700_000_100_000,
        )
        self.assertEqual(decision.scope, ProtectionScope.MIRROR_LOCAL)
        self.assertEqual(decision.quarantine_mirrors, ("DCM-B",))
        scopes = {(a.channel, a.mirror_key): a.scope for a in decision.alarms}
        self.assertEqual(
            scopes[("ln2_flow_lpm", "DCM-B")], ProtectionScope.MIRROR_LOCAL
        )
        self.assertEqual(
            scopes[("photon_flux_log", "DCM-A")], ProtectionScope.BEAMLINE_LOCAL
        )

    def test_empty_anomalies_is_unresolved(self) -> None:
        decision = self.arbiter.adjudicate(
            "BL07-DCM", (), mirror_keys=("DCM-A", "DCM-B")
        )
        self.assertEqual(decision.scope, ProtectionScope.UNRESOLVED)
        self.assertEqual(decision.alarms, ())


class TestFieldConditionRegistry(unittest.TestCase):
    def test_profiles_are_per_beamline_and_bounded(self) -> None:
        registry = FieldConditionRegistry(event_window_max=64)
        for idx in range(5_000):
            bl = f"BL{idx % 4:02d}"
            registry.observe_channel_values(bl, "ln2_flow_lpm", [18.4 + idx * 1e-6])
            registry.record_anomalies([
                _anomaly(bl, f"DCM-{chr(65 + idx % 2)}", cycle=idx),
            ])
        self.assertLessEqual(len(registry.event_log), 64)
        profile0 = registry.profile_for("BL00")
        profile1 = registry.profile_for("BL01")
        self.assertIsNotNone(profile0.baseline("ln2_flow_lpm"))
        # Separate beamline summaries must not be merged.
        self.assertNotEqual(
            profile0.baseline("ln2_flow_lpm").center,
            profile1.baseline("ln2_flow_lpm").center,
        )
        snapshot = registry.snapshot()
        self.assertEqual(len(snapshot["beamlines"]), 4)
        self.assertLessEqual(registry.retained_state_count(), 4 * 1 + 64)

    def test_profile_serialization_round_trip(self) -> None:
        registry = FieldConditionRegistry()
        registry.observe_channel_values("BL14-ID", "heat_load_w", [480.2, 481.5])
        profile = registry.profile_for("BL14-ID")
        restored = FieldConditionProfile.from_dict(profile.to_dict())
        self.assertEqual(restored.beamline_id, "BL14-ID")
        self.assertAlmostEqual(restored.center("heat_load_w"), 480.85, places=6)


class TestAdaptiveThresholdsUseFieldConditions(unittest.TestCase):
    """Different beamline envelopes must not trigger fixed-threshold false alarms."""

    def test_low_nominal_ln2_beamline_healthy_values_are_quiet(self) -> None:
        from synchrotron_mono.beamline_packets import CrystalTelemetryFrame

        # A cryo loop whose normal flow is ~8 L/min would false-alarm under a
        # naive fixed "flow < 10" threshold; the learned profile adapts.
        profile = FieldConditionProfile(
            beamline_id="BL-LOW-LN2",
            baselines=(
                ChannelBaseline("ln2_flow_lpm", 8.0, 0.2, count=64),
                ChannelBaseline("heat_load_w", 300.0, 5.0, count=64),
                ChannelBaseline("photon_flux_log", 12.0, 0.1, count=64),
            ),
        )
        fence = PhotonDriftFenceService()
        frames = (
            CrystalTelemetryFrame("l1", "BL-LOW-LN2", "DCM-A", 1000, 1.425e5, 7.9, 300.0, 12.0, 0.04, -0.01),
            CrystalTelemetryFrame("l2", "BL-LOW-LN2", "DCM-B", 1000, 1.425e5, 8.1, 301.0, 12.1, 0.04, -0.01),
        )
        decision = fence.evaluate_mirrors(
            "BL-LOW-LN2", frames, field_profile=profile
        )
        self.assertEqual(decision.quarantined_mirrors, ())
        self.assertEqual(decision.field_alarms, ())

        # A real cutoff (near zero) is still caught even with the low baseline.
        bad_frames = (
            CrystalTelemetryFrame("l1", "BL-LOW-LN2", "DCM-A", 1000, 1.425e5, 8.0, 300.0, 12.0, 0.04, -0.01),
            CrystalTelemetryFrame("l2", "BL-LOW-LN2", "DCM-B", 1000, 1.425e5, 0.3, 700.0, 2.0, 20.0, -12.0),
        )
        bad_decision = fence.evaluate_mirrors(
            "BL-LOW-LN2", bad_frames, field_profile=profile
        )
        self.assertIn("DCM-B", bad_decision.quarantined_mirrors)

    def test_bl14_high_heat_baseline_does_not_false_alarm(self) -> None:
        from synchrotron_mono.beamline_packets import CrystalTelemetryFrame

        profile = FieldConditionProfile(
            beamline_id="BL14-ID",
            baselines=(
                ChannelBaseline("ln2_flow_lpm", 21.14, 0.05, count=64),
                ChannelBaseline("heat_load_w", 480.6, 0.9, count=64),
                ChannelBaseline("photon_flux_log", 14.13, 0.03, count=64),
            ),
        )
        fence = PhotonDriftFenceService()
        frames = (
            CrystalTelemetryFrame("b1", "BL14-ID", "DCM-A", 1000, 265000.0, 21.15, 480.2, 14.12, -0.028, 0.019),
            CrystalTelemetryFrame("b2", "BL14-ID", "DCM-B", 1000, 265000.0, 21.12, 481.5, 14.16, -0.031, 0.021),
        )
        decision = fence.evaluate_mirrors("BL14-ID", frames, field_profile=profile)
        self.assertEqual(decision.quarantined_mirrors, ())
        self.assertEqual(decision.field_alarms, ())


if __name__ == "__main__":
    unittest.main()
