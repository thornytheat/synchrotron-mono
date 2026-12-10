"""Bounded-memory/history scaling and HTTP surface for field protection."""

from __future__ import annotations

import json
import unittest

from synchrotron_mono.beam_parity_suite import BeamParitySuite
from synchrotron_mono.http_api import BeamlineRouter
from synchrotron_mono.pipeline import MonochromatorPipeline
from synchrotron_mono.photon_drift_fence import (
    FieldAnomaly,
    FieldConditionRegistry,
    KIND_RING_FLUX_COLLAPSE,
)
from synchrotron_mono.beamline_packets import CrystalTelemetryFrame


class TestHistoryDoesNotGrowState(unittest.TestCase):
    def test_registry_event_log_is_capped_despite_unbounded_feed(self) -> None:
        registry = FieldConditionRegistry(event_window_max=64)
        for idx in range(10_000):
            beamline = f"BL{idx % 3}"
            registry.observe_channel_values(beamline, "ln2_flow_lpm", [18.4])
            registry.record_anomalies([
                FieldAnomaly(
                    beamline_id=beamline, mirror_key="DCM-B",
                    channel="photon_flux_log", kind=KIND_RING_FLUX_COLLAPSE,
                    observed=1.0, reference=12.5, ratio=0.08,
                    ring_cycle_ns=idx,
                )
            ])
        self.assertEqual(len(registry.event_log), 64)
        # Three beamlines x one channel summary plus capped log.
        self.assertLessEqual(registry.retained_state_count(), 3 + 64)

    def test_commit_latency_flat_across_seeded_history(self) -> None:
        pipeline = MonochromatorPipeline(db_path=":memory:")
        try:
            probe = pipeline.run_history_scaling_probe(
                history_sizes=(0, 16, 64), scan_frames=128, microbatch_size=8
            )
            self.assertTrue(probe["latency_history_ok"], msg=probe)
            self.assertEqual(len(probe["samples"]), 3)
            for sample in probe["samples"]:
                self.assertTrue(sample["recompute_consistent"])
        finally:
            pipeline.close()

    def test_large_scan_memory_benchmark_stays_linear(self) -> None:
        suite = BeamParitySuite()
        result = suite.run_memory_benchmark(items=1200, batches=12)
        self.assertTrue(result.linear_memory_ok, msg=result.to_dict())
        self.assertLess(result.bytes_per_item, 8192.0)
        self.assertLessEqual(result.scale_ratio_2x, 3.2)


class TestHttpFieldProtectionSurface(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = MonochromatorPipeline(db_path=":memory:")
        self.router = BeamlineRouter(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def _commit_body(self, frames, batch_key="http-two-mirror-fault", expected=0):
        return json.dumps({
            "beamline_id": "BL07-DCM",
            "batch_key": batch_key,
            "cutoff_cycle_ns": 1_700_000_200_000,
            "expected_optics_version": expected,
            "microbatch_size": 4,
            "frames": frames,
        }).encode("utf-8")

    def test_commit_response_carries_scope_and_isolates_fault(self) -> None:
        frames = [
            {
                "frame_id": "http-a", "beamline_id": "BL07-DCM", "mirror_key": "DCM-A",
                "ring_cycle_ns": 1_700_000_100_000, "bragg_urad": 142500.1,
                "ln2_flow_lpm": 18.4, "heat_load_w": 315.0, "photon_flux_log": 12.5,
                "grad_pitch": 0.04, "grad_roll": -0.01, "optics_version": 0,
            },
            {
                "frame_id": "http-bad", "beamline_id": "BL07-DCM", "mirror_key": "DCM-B",
                "ring_cycle_ns": 1_700_000_100_000, "bragg_urad": 142500.1,
                "ln2_flow_lpm": 0.2, "heat_load_w": 950.0, "photon_flux_log": 2.0,
                "grad_pitch": 40.0, "grad_roll": -30.0, "optics_version": 0,
            },
        ]
        status, body = self.router.dispatch(
            "POST", "/api/v1/beamline/commit", self._commit_body(frames)
        )
        self.assertEqual(status, 201, msg=body)
        self.assertEqual(body["quarantined_mirrors"], ["DCM-B"])
        self.assertEqual(body["protection_scope"], "mirror_local")
        self.assertIsNotNone(body["field_protection"])
        self.assertEqual(body["field_protection"]["scope"], "mirror_local")
        self.assertTrue(body["field_alarms"])

        status, scope_doc = self.router.dispatch(
            "GET", "/api/v1/beamline/field-scope?beamline_id=BL07-DCM"
        )
        self.assertEqual(status, 200)
        self.assertEqual(scope_doc["beamline_id"], "BL07-DCM")
        self.assertIn("profile", scope_doc)

    def test_field_profile_payload_is_accepted(self) -> None:
        profile = {
            "beamline_id": "BL07-DCM",
            "ring_id": "RING-TEST",
            "baselines": [
                {"channel": "ln2_flow_lpm", "center": 18.4, "scale": 0.1, "count": 10},
                {"channel": "heat_load_w", "center": 315.0, "scale": 3.0, "count": 10},
                {"channel": "photon_flux_log", "center": 12.5, "scale": 0.05, "count": 10},
            ],
        }
        frames = [
            {
                "frame_id": "p1", "beamline_id": "BL07-DCM", "mirror_key": "DCM-A",
                "ring_cycle_ns": 1000, "bragg_urad": 142500.1,
                "ln2_flow_lpm": 18.4, "heat_load_w": 315.0, "photon_flux_log": 12.5,
                "grad_pitch": 0.04, "grad_roll": -0.01,
            },
            {
                "frame_id": "p2", "beamline_id": "BL07-DCM", "mirror_key": "DCM-B",
                "ring_cycle_ns": 1000, "bragg_urad": 142500.1,
                "ln2_flow_lpm": 18.5, "heat_load_w": 314.0, "photon_flux_log": 12.4,
                "grad_pitch": 0.041, "grad_roll": -0.01,
            },
        ]
        payload = json.dumps({
            "beamline_id": "BL07-DCM", "batch_key": "profile-ok",
            "cutoff_cycle_ns": 2000, "expected_optics_version": 0,
            "frames": frames, "field_profile": profile,
        }).encode()
        status, body = self.router.dispatch("POST", "/api/v1/beamline/commit", payload)
        self.assertEqual(status, 201, msg=body)
        self.assertEqual(body["quarantined_mirrors"], [])
        self.assertEqual(body["protection_scope"], "unresolved")

    def test_field_scope_route_requires_beamline(self) -> None:
        status, body = self.router.dispatch("GET", "/api/v1/beamline/field-scope")
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "validation_error")


if __name__ == "__main__":
    unittest.main()
