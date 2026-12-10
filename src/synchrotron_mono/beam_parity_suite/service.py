"""Cross-schedule parity probe and tracemalloc O(N) linear-memory benchmark."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from synchrotron_mono.beam_parity_suite.contracts import (
    MemoryBenchResult,
    ParityProbeReport,
    ParityScenarioResult,
    SyntheticDatasetConfig,
)
from synchrotron_mono.beamline_packets.contracts import (
    CrystalTelemetryFrame,
    PacketSliceRequest,
)
from synchrotron_mono.beamline_packets.service import PacketSlicerService
from synchrotron_mono.bragg_angle_norm.service import BraggMomentAligner
from synchrotron_mono.mirror_shard_fold.contracts import FoldedBeamlineResult
from synchrotron_mono.mirror_shard_fold.service import MirrorShardReducer
from synchrotron_mono.photon_drift_fence.service import PhotonDriftFenceService
from synchrotron_mono.piezo_grad_sched.service import PiezoGradientScheduler


def generate_crystal_frames(
    config: SyntheticDatasetConfig | None = None,
) -> tuple[tuple[CrystalTelemetryFrame, ...], int]:
    """Generate deterministic synchrotron crystal-encoder telemetry frames."""
    cfg = config or SyntheticDatasetConfig()
    rng = random.Random(cfg.seed)
    base_ns = 1_700_000_000_000
    frames: list[CrystalTelemetryFrame] = []

    for idx in range(cfg.frame_count):
        sign = 1.0 if idx % 2 == 0 else -1.0
        frames.append(
            CrystalTelemetryFrame(
                frame_id=f"{cfg.beamline_id.lower()}-f{idx:05d}",
                beamline_id=cfg.beamline_id,
                mirror_key=cfg.mirror_keys[idx % len(cfg.mirror_keys)],
                ring_cycle_ns=base_ns + idx * 1000,
                bragg_urad=cfg.bragg_baseline_urad + rng.uniform(-0.25, 0.25),
                ln2_flow_lpm=18.4 + rng.uniform(-0.15, 0.15),
                heat_load_w=315.0 + rng.uniform(-4.0, 4.0),
                photon_flux_log=12.5 + rng.uniform(-0.08, 0.08),
                grad_pitch=sign * (0.025 + rng.uniform(0.0, 0.09)) + 1e-9 * idx,
                grad_roll=-sign * (0.012 + rng.uniform(0.0, 0.05)) - 1e-9 * idx,
                optics_version=cfg.optics_version,
            )
        )

    cutoff_ns = base_ns + max(0, cfg.frame_count - 1) * 1000
    if cfg.include_padding:
        frames = list(PacketSlicerService().interleave_padding(frames, pad_every=3))
    if cfg.include_future_frames:
        frames.append(
            CrystalTelemetryFrame(
                f"{cfg.beamline_id.lower()}-future-leak", cfg.beamline_id,
                cfg.mirror_keys[0], cutoff_ns + 50_000, cfg.bragg_baseline_urad + 55.0,
                14.0, 600.0, 13.5, 9.5, -8.2, optics_version=cfg.optics_version,
            )
        )
    return tuple(frames), cutoff_ns


class BeamParitySuite:
    """Verifies bit-level schedule invariance and linear memory scaling."""

    def __init__(
        self,
        slicer: PacketSlicerService | None = None,
        aligner: BraggMomentAligner | None = None,
        reducer: MirrorShardReducer | None = None,
        fence: PhotonDriftFenceService | None = None,
        scheduler: PiezoGradientScheduler | None = None,
    ) -> None:
        self._slicer = slicer or PacketSlicerService()
        self._aligner = aligner or BraggMomentAligner()
        self._reducer = reducer or MirrorShardReducer()
        self._fence = fence or PhotonDriftFenceService()
        self._scheduler = scheduler or PiezoGradientScheduler()

    def _run_schedule(
        self,
        beamline_id: str,
        chunks: Sequence[Sequence[CrystalTelemetryFrame]],
        mirror_weights: dict[str, float],
        optics_version: int,
    ) -> tuple[FoldedBeamlineResult, float, float]:
        partials = [self._reducer.fold_frames(beamline_id, c, mirror_weights) for c in chunks if c]
        merged = self._reducer.merge_results(beamline_id, partials)
        init_state = self._scheduler.initial_state(beamline_id, optics_version=optics_version)
        next_state, _ = self._scheduler.replay_microbatches(init_state, partials)
        return merged, next_state.pitch_offset_urad, next_state.roll_offset_urad

    def run_parity_probe(
        self,
        beamline_id: str,
        frames: Sequence[CrystalTelemetryFrame],
        cutoff_cycle_ns: int,
        *,
        expected_optics_version: int = 0,
        microbatch_size: int = 4,
        tolerance: float = 1e-12,
        shuffle_seed: int = 9809,
    ) -> ParityProbeReport:
        """Compare 6 execution schedules and retraction cancellation against full batch."""
        base_slice = self._slicer.slice_packet(
            PacketSliceRequest(beamline_id, "parity-ref", cutoff_cycle_ns, tuple(frames), expected_optics_version)
        )
        self._aligner.align_slice(base_slice)
        weights = self._fence.evaluate_mirrors(
            beamline_id, base_slice.active_frames, expected_optics_version=expected_optics_version
        ).accepted_weights
        active = base_slice.active_frames

        ref_fold, ref_pitch, ref_roll = self._run_schedule(beamline_id, (active,), weights, expected_optics_version)
        shuffled_list = list(active)
        random.Random(shuffle_seed).shuffle(shuffled_list)
        shard_map = self._slicer.partition_by_mirror(base_slice)
        padded_slice = self._slicer.slice_packet(
            PacketSliceRequest(
                beamline_id, "parity-padded", cutoff_cycle_ns,
                self._slicer.interleave_padding(active, pad_every=2), expected_optics_version,
            )
        )

        schedules = [
            ("full", (active,)),
            ("single", tuple((item,) for item in active)),
            ("micro", self._slicer.split_microbatches(active, microbatch_size)),
            ("shuffled", self._slicer.split_microbatches(shuffled_list, microbatch_size)),
            ("multi_mirror", tuple(shard_map[k] for k in sorted(shard_map))),
            ("padded", self._slicer.split_microbatches(padded_slice.active_frames, microbatch_size)),
        ]

        scenarios: list[ParityScenarioResult] = []
        max_err, all_ok = 0.0, True
        for mode, chunks in schedules:
            folded, step_pitch, step_roll = self._run_schedule(beamline_id, chunks, weights, expected_optics_version)
            p_err = abs(folded.weighted_pitch_mean - ref_fold.weighted_pitch_mean)
            r_err = abs(folded.weighted_roll_mean - ref_fold.weighted_roll_mean)
            local_err = max(p_err, r_err, abs(step_pitch - ref_pitch), abs(step_roll - ref_roll))
            max_err = max(max_err, local_err)
            matched = (
                local_err <= tolerance
                and folded.canonical_digest == ref_fold.canonical_digest
                and folded.total_active == ref_fold.total_active
            )
            all_ok = all_ok and matched
            scenarios.append(
                ParityScenarioResult(
                    mode, folded.total_active, folded.weighted_pitch_mean, folded.weighted_roll_mean,
                    step_pitch, step_roll, p_err, r_err, folded.canonical_digest, matched,
                )
            )

        split_idx = max(1, len(active) // 2)
        first_half = self._reducer.fold_frames(beamline_id, active[:split_idx], weights)
        second_half = self._reducer.fold_frames(beamline_id, active[split_idx:], weights)
        after_retract = self._reducer.retract_result(
            self._reducer.merge_results(beamline_id, (first_half, second_half)), first_half
        )
        retract_p = abs(after_retract.weighted_pitch_mean - second_half.weighted_pitch_mean)
        retract_r = abs(after_retract.weighted_roll_mean - second_half.weighted_roll_mean)
        if max(retract_p, retract_r) > tolerance:
            all_ok = False

        return ParityProbeReport(
            beamline_id, "full", tolerance, all_ok, max_err, retract_p, retract_r, tuple(scenarios)
        )

    def _measure_single_run(self, items: int, batches: int) -> tuple[float, list[float], int]:
        cfg = SyntheticDatasetConfig(beamline_id="BL07-BENCH", frame_count=items, seed=9809 + items)
        frames, cutoff_ns = generate_crystal_frames(cfg)
        chunks = self._slicer.split_microbatches(frames, max(1, (items + batches - 1) // batches))

        latencies_ms: list[float] = []
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()

        t0 = time.perf_counter()
        partials: list[FoldedBeamlineResult] = []
        for idx, chunk in enumerate(chunks):
            b0 = time.perf_counter()
            sliced = self._slicer.slice_packet(PacketSliceRequest(cfg.beamline_id, f"bench-{idx}", cutoff_ns, chunk))
            self._aligner.align_slice(sliced)
            decision = self._fence.evaluate_mirrors(cfg.beamline_id, sliced.active_frames)
            partials.append(self._reducer.fold_frames(cfg.beamline_id, sliced.active_frames, decision.accepted_weights))
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)

        self._reducer.merge_results(cfg.beamline_id, partials)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        return elapsed_ms, latencies_ms, peak_bytes

    def run_memory_benchmark(self, *, items: int = 1200, batches: int = 12) -> MemoryBenchResult:
        """Benchmark throughput, p95 latency, and O(N) linear memory scaling."""
        if items <= 0 or batches <= 0:
            raise ValueError("items and batches must be positive")
        _, _, peak_half = self._measure_single_run(max(100, items // 2), max(1, batches // 2))
        elapsed_ms, latencies_ms, peak_full = self._measure_single_run(items, batches)
        sorted_lat = sorted(latencies_ms)
        p95_ms = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))] if sorted_lat else 0.0
        throughput = items / max(elapsed_ms / 1000.0, 1e-9)
        bytes_per_item = peak_full / float(items)
        scale_ratio = peak_full / float(max(1, peak_half))
        return MemoryBenchResult(
            items, batches, round(elapsed_ms, 3), round(throughput, 2), round(p95_ms, 3),
            round(peak_full / 1024.0, 2), round(bytes_per_item, 2), round(scale_ratio, 3),
            scale_ratio <= 3.2 and bytes_per_item < 8192.0,
        )
