"""Tests for synchrotron_mono.beam_parity_suite."""

from __future__ import annotations

import unittest

from synchrotron_mono.beam_parity_suite import (
    BeamParitySuite,
    SyntheticDatasetConfig,
    generate_crystal_frames,
)


class TestBeamParitySuite(unittest.TestCase):
    def setUp(self) -> None:
        self.suite = BeamParitySuite()

    def test_six_schedule_parity_probe_matches_within_tolerance(self) -> None:
        frames, cutoff_ns = generate_crystal_frames(
            SyntheticDatasetConfig(
                beamline_id="BL07-DCM",
                frame_count=48,
                seed=9809,
                include_padding=True,
                include_future_frames=True,
            )
        )
        report = self.suite.run_parity_probe("BL07-DCM", frames, cutoff_ns)
        self.assertTrue(report.all_matched)
        self.assertEqual(len(report.scenarios), 6)
        self.assertLessEqual(report.max_abs_error, 1e-12)
        self.assertLessEqual(report.retraction_pitch_residual, 1e-12)
        self.assertLessEqual(report.retraction_roll_residual, 1e-12)

    def test_all_schedule_modes_share_identical_canonical_digest(self) -> None:
        frames, cutoff_ns = generate_crystal_frames(
            SyntheticDatasetConfig(beamline_id="BL14-ID", frame_count=36, seed=101)
        )
        report = self.suite.run_parity_probe("BL14-ID", frames, cutoff_ns)
        digests = {scenario.canonical_digest for scenario in report.scenarios}
        self.assertEqual(len(digests), 1)
        self.assertEqual(
            [s.mode for s in report.scenarios],
            ["full", "single", "micro", "shuffled", "multi_mirror", "padded"],
        )

    def test_synthetic_generator_is_deterministic_by_seed(self) -> None:
        cfg = SyntheticDatasetConfig(frame_count=20, seed=777, include_padding=True)
        f1, c1 = generate_crystal_frames(cfg)
        f2, c2 = generate_crystal_frames(cfg)
        self.assertEqual(f1, f2)
        self.assertEqual(c1, c2)

    def test_linear_memory_benchmark_reports_valid_metrics(self) -> None:
        res = self.suite.run_memory_benchmark(items=400, batches=8)
        self.assertEqual(res.items, 400)
        self.assertEqual(res.batches, 8)
        self.assertGreater(res.throughput_items_per_s, 0.0)
        self.assertGreaterEqual(res.p95_ms, 0.0)
        self.assertGreater(res.peak_memory_kb, 0.0)
        self.assertTrue(res.linear_memory_ok)

    def test_benchmark_rejects_non_positive_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.suite.run_memory_benchmark(items=0, batches=4)
        with self.assertRaises(ValueError):
            self.suite.run_memory_benchmark(items=100, batches=0)

    def test_report_serialization_is_json_ready(self) -> None:
        frames, cutoff_ns = generate_crystal_frames(
            SyntheticDatasetConfig(frame_count=16, seed=55)
        )
        report = self.suite.run_parity_probe("BL07-DCM", frames, cutoff_ns)
        payload = report.to_dict()
        self.assertEqual(payload["reference_mode"], "full")
        self.assertTrue(payload["all_matched"])
        self.assertEqual(len(payload["scenarios"]), 6)


if __name__ == "__main__":
    unittest.main()
