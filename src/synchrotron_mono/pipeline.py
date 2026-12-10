"""End-to-end synchrotron monochromator calibration pipeline orchestration."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from synchrotron_mono.beam_parity_suite import (
    BeamParitySuite,
    SyntheticDatasetConfig,
    generate_crystal_frames,
)
from synchrotron_mono.beamline_packets import (
    CrystalTelemetryFrame,
    PacketSliceRequest,
    PacketSlicerService,
)
from synchrotron_mono.bragg_angle_norm import BraggMomentAligner
from synchrotron_mono.mirror_shard_fold import MirrorShardReducer
from synchrotron_mono.optics_wal_ledger import (
    CommitRecordInput,
    OptimisticConcurrencyError,
    OpticsWalLedger,
)
from synchrotron_mono.photon_drift_fence import (
    KIND_RING_FLUX_COLLAPSE,
    FieldAnomaly,
    FieldConditionProfile,
    FieldConditionRegistry,
    PhotonDriftFenceService,
    ProtectionScope,
    StaleOpticsVersionError,
)
from synchrotron_mono.piezo_grad_sched import (
    OpticsVersionMismatchError,
    PiezoAccumulatorState,
    PiezoGradientScheduler,
    PiezoStepConfig,
)


class MonochromatorPipeline:
    """Coordinates telemetry slicing, moment normalization, folding, and WAL commits."""

    def __init__(self, db_path: str = ":memory:", *, step_config: PiezoStepConfig | None = None) -> None:
        self._lock = threading.RLock()
        self._slicer = PacketSlicerService()
        self._aligner = BraggMomentAligner()
        self._reducer = MirrorShardReducer()
        self._fence = PhotonDriftFenceService()
        self._scheduler = PiezoGradientScheduler(step_config)
        self._ledger = OpticsWalLedger(db_path=db_path)
        self._parity = BeamParitySuite(
            slicer=self._slicer, aligner=self._aligner, reducer=self._reducer,
            fence=self._fence, scheduler=self._scheduler,
        )
        self._accumulators: dict[str, PiezoAccumulatorState] = {}

    @property
    def ledger(self) -> OpticsWalLedger:
        return self._ledger

    @property
    def parity_suite(self) -> BeamParitySuite:
        return self._parity

    @property
    def field_registry(self):
        """Bounded per-beamline field-condition profiles and ring-event log."""
        return self._fence.registry

    @property
    def protection_arbiter(self):
        return self._fence.arbiter

    def close(self) -> None:
        self._ledger.close()

    def field_scope_snapshot(self, beamline_id: str) -> dict[str, Any]:
        """Return the learned field profile and recent scope-correlation events."""
        with self._lock:
            return self._fence.registry.snapshot(beamline_id)

    def get_accumulator_state(self, beamline_id: str) -> PiezoAccumulatorState:
        """Load or synchronize the active fenced piezo accumulator for a beamline."""
        with self._lock:
            latest = self._ledger.get_latest_revision(beamline_id)
            state = self._accumulators.get(beamline_id)
            if latest is None:
                if state is None:
                    state = self._scheduler.initial_state(beamline_id, optics_version=0)
                    self._accumulators[beamline_id] = state
                return state
            if state is None or state.optics_version != latest.optics_version:
                state = self._scheduler.initial_state(
                    beamline_id, optics_version=latest.optics_version,
                    pitch_offset_urad=latest.pitch_offset_urad,
                    roll_offset_urad=latest.roll_offset_urad, step_index=latest.step_index,
                )
                self._accumulators[beamline_id] = state
            return state

    def commit_batch(
        self,
        request: PacketSliceRequest,
        *,
        microbatch_size: int = 4,
        strict_version: bool = False,
        field_profile: FieldConditionProfile | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute full numerical alignment and commit one idempotent calibration batch."""
        with self._lock:
            if isinstance(field_profile, dict):
                field_profile = FieldConditionProfile.from_dict(field_profile)
            packet_slice = self._slicer.slice_packet(request)
            norm_report = self._aligner.align_slice(packet_slice)
            fence_decision = self._fence.evaluate_mirrors(
                request.beamline_id, packet_slice.active_frames,
                expected_optics_version=request.expected_optics_version, strict_version=strict_version,
                field_profile=field_profile,
            )
            accepted_ids = set(fence_decision.accepted_frame_ids)
            surviving = tuple(f for f in packet_slice.active_frames if f.frame_id in accepted_ids)
            chunks = self._slicer.split_microbatches(surviving, microbatch_size)
            partials = [
                self._reducer.fold_frames(request.beamline_id, chunk, fence_decision.accepted_weights)
                for chunk in chunks
            ]
            folded = self._reducer.merge_results(request.beamline_id, partials)
            state = self.get_accumulator_state(request.beamline_id)

            # O(1) primary-key lookup: the commit hot path must not load the beamline's
            # full commit history (latency/memory bounded by this scan, not the past).
            existing_commit = self._ledger.get_commit(request.batch_key)
            already_committed = existing_commit is not None
            if existing_commit is not None and existing_commit.retracted:
                # A retracted/rollback-invalidated batch key is a late old-epoch
                # message: its old result must never be served as live again.
                raise OptimisticConcurrencyError(
                    f"batch_key {request.batch_key} was retracted or invalidated by a "
                    f"rollback; late replay of the old optics result is fenced"
                )

            if not already_committed:
                self._scheduler.assert_optics_version(state, request.expected_optics_version)
                next_state, receipt = self._scheduler.replay_microbatches(state, partials)
            else:
                replay_base = self._scheduler.initial_state(
                    request.beamline_id, optics_version=request.expected_optics_version,
                    pitch_offset_urad=state.pitch_offset_urad, roll_offset_urad=state.roll_offset_urad,
                    step_index=state.step_index,
                )
                next_state, receipt = self._scheduler.replay_microbatches(replay_base, partials)

            quarantined_rows = tuple(
                (item.mirror_key, item.reason, item.mad_zscore)
                for item in fence_decision.assessments
                if item.quarantined
            )
            outcome = self._ledger.commit_batch(
                CommitRecordInput(
                    beamline_id=request.beamline_id, batch_key=request.batch_key,
                    expected_optics_version=request.expected_optics_version,
                    step_index=receipt.step_index, mirror_count=len(folded.mirror_buckets),
                    active_frames=folded.total_active, pitch_grad_sum=folded.pitch_total.total,
                    roll_grad_sum=folded.roll_total.total, weight_sum=folded.weight_total.total,
                    delta_pitch_urad=receipt.delta_pitch_urad, delta_roll_urad=receipt.delta_roll_urad,
                    new_pitch_offset_urad=receipt.new_pitch_offset_urad,
                    new_roll_offset_urad=receipt.new_roll_offset_urad,
                    canonical_digest=folded.canonical_digest, quarantined_mirrors=quarantined_rows,
                )
            )
            if not outcome.idempotent_replay:
                self._accumulators[request.beamline_id] = next_state

            return {
                "beamline_id": request.beamline_id, "batch_key": request.batch_key,
                "idempotent_replay": outcome.idempotent_replay,
                "optics_version": outcome.revision.optics_version,
                "head_optics_version": self._ledger.get_latest_revision(request.beamline_id).optics_version,
                "active_frames": folded.total_active,
                "excluded_future_count": packet_slice.excluded_future_count,
                "excluded_masked_count": packet_slice.excluded_masked_count,
                "rejected_stale_count": fence_decision.rejected_stale_count,
                "quarantined_mirrors": list(fence_decision.quarantined_mirrors),
                "attenuated_mirrors": list(fence_decision.attenuated_mirrors),
                "protection_scope": fence_decision.protection_scope,
                "field_protection": (
                    None if fence_decision.scope_decision is None
                    else fence_decision.scope_decision.to_dict()
                ),
                "field_alarms": [item.to_dict() for item in fence_decision.field_alarms],
                "zero_variance_channels": list(norm_report.zero_variance_channels),
                "canonical_digest": folded.canonical_digest,
                "revision": outcome.revision.to_dict(), "step_receipt": receipt.to_dict(),
            }

    def _replay_active_commits(self, beamline_id: str, commits) -> PiezoAccumulatorState:
        """Replay surviving commit aggregates from a clean epoch (consistent recompute)."""
        initial = self._scheduler.initial_state(beamline_id, optics_version=0)
        return self._scheduler.replay_commit_records(initial, commits)

    def recompute_beamline(self, beamline_id: str) -> dict[str, Any]:
        """Recompute piezo offsets from active commits and compare with the WAL head.

        This is the rollback/retraction consistency anchor: sharded and whole-batch
        folds feed the same compensated aggregates, and replaying the surviving
        commit sequence from epoch zero must reproduce the fenced head offsets.
        """
        with self._lock:
            commits = tuple(c for c in self._ledger.list_commits(beamline_id) if not c.retracted)
            state = self._replay_active_commits(beamline_id, commits)
            latest = self._ledger.get_latest_revision(beamline_id)
            head_pitch = None if latest is None else latest.pitch_offset_urad
            head_roll = None if latest is None else latest.roll_offset_urad
            pitch_err = None if head_pitch is None else abs(state.pitch_offset_urad - head_pitch)
            roll_err = None if head_roll is None else abs(state.roll_offset_urad - head_roll)
            tolerance = 1e-12
            return {
                "beamline_id": beamline_id,
                "active_commit_count": len(commits),
                "recomputed_pitch_urad": state.pitch_offset_urad,
                "recomputed_roll_urad": state.roll_offset_urad,
                "recomputed_step_index": state.step_index,
                "head_optics_version": None if latest is None else latest.optics_version,
                "head_pitch_urad": head_pitch,
                "head_roll_urad": head_roll,
                "pitch_recompute_error": pitch_err,
                "roll_recompute_error": roll_err,
                "consistent": (
                    latest is not None
                    and pitch_err is not None and roll_err is not None
                    and pitch_err <= tolerance and roll_err <= tolerance
                ),
            }

    def retract_batch(self, beamline_id: str, batch_key: str) -> dict[str, Any]:
        """Retract a committed batch and fence downstream accumulators at a new epoch."""
        with self._lock:
            def _recompute(active_records):
                replayed = self._replay_active_commits(beamline_id, active_records)
                return replayed.pitch_offset_urad, replayed.roll_offset_urad, replayed.step_index

            outcome = self._ledger.retract_commit(beamline_id, batch_key, recompute=_recompute)
            state = self.get_accumulator_state(beamline_id)
            if state.optics_version < outcome.new_optics_version:
                self._accumulators[beamline_id] = self._scheduler.reset_for_version(
                    state, new_optics_version=outcome.new_optics_version,
                    restored_pitch_urad=outcome.recomputed_pitch_urad,
                    restored_roll_urad=outcome.recomputed_roll_urad,
                    step_index=outcome.active_commit_count,
                )
            return {
                "beamline_id": outcome.beamline_id,
                "retracted_batch_key": outcome.retracted_batch_key,
                "previous_version": outcome.previous_version,
                "new_optics_version": outcome.new_optics_version,
                "recomputed_pitch_urad": outcome.recomputed_pitch_urad,
                "recomputed_roll_urad": outcome.recomputed_roll_urad,
                "active_commit_count": outcome.active_commit_count,
                "accumulator_state": self.get_accumulator_state(beamline_id).to_dict(),
            }

    def rollback_beamline(self, beamline_id: str, target_version: int) -> dict[str, Any]:
        """Roll back optics state and isolate any stale downstream microbatch buffers."""
        with self._lock:
            outcome = self._ledger.rollback_to_version(beamline_id, target_version)
            state = self.get_accumulator_state(beamline_id)
            if state.optics_version < outcome.new_optics_version:
                self._accumulators[beamline_id] = self._scheduler.reset_for_version(
                    state, new_optics_version=outcome.new_optics_version,
                    restored_pitch_urad=outcome.restored_pitch_urad,
                    restored_roll_urad=outcome.restored_roll_urad,
                    step_index=outcome.restored_step_index,
                )
            return {
                "beamline_id": outcome.beamline_id, "from_version": outcome.from_version,
                "restored_target_version": outcome.restored_target_version,
                "new_optics_version": outcome.new_optics_version,
                "invalidated_commits": outcome.invalidated_commits,
                "restored_pitch_urad": outcome.restored_pitch_urad,
                "restored_roll_urad": outcome.restored_roll_urad,
                "accumulator_state": self.get_accumulator_state(beamline_id).to_dict(),
            }

    def get_revisions(self, beamline_id: str) -> dict[str, Any]:
        snapshot = self._ledger.snapshot_summary(beamline_id)
        snapshot["accumulator_state"] = self.get_accumulator_state(beamline_id).to_dict()
        return snapshot

    def load_sample_request(self, sample_path: Path) -> PacketSliceRequest:
        raw = json.loads(sample_path.read_text(encoding="utf-8"))
        frames = tuple(CrystalTelemetryFrame.from_dict(item) for item in raw.get("frames", []))
        return PacketSliceRequest(
            str(raw["beamline_id"]), str(raw["batch_key"]), int(raw["cutoff_cycle_ns"]),
            frames, int(raw.get("expected_optics_version", 0)),
        )

    def run_demo(self, sample_dir: Path | None = None) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        if sample_dir is not None and sample_dir.exists():
            for path in sorted(sample_dir.glob("*.json")):
                results.append(self.commit_batch(self.load_sample_request(path)))
        if not results:
            frames, cutoff_ns = generate_crystal_frames(
                SyntheticDatasetConfig(beamline_id="BL07-DCM", frame_count=32, include_padding=True, include_future_frames=True)
            )
            results.append(
                self.commit_batch(PacketSliceRequest("BL07-DCM", "demo-bl07-001", cutoff_ns, frames, 0))
            )
        return {
            "mode": "demo", "db_journal_mode": self._ledger.get_journal_mode(),
            "committed_batches": len(results), "results": results,
        }

    @staticmethod
    def _frame_with_version(frame: CrystalTelemetryFrame, optics_version: int) -> CrystalTelemetryFrame:
        return CrystalTelemetryFrame(**{**frame.to_dict(), "optics_version": optics_version})

    def run_history_scaling_probe(
        self,
        *,
        history_sizes: tuple[int, ...] = (0, 32, 128),
        scan_frames: int = 256,
        microbatch_size: int = 8,
    ) -> dict[str, Any]:
        """Time a fixed-size scan after seeding increasing committed history.

        The commit hot path uses primary-key batch lookup and bounded field
        summaries, so per-scan latency must stay flat as history grows.
        """
        samples: list[dict[str, Any]] = []
        for history_batches in history_sizes:
            probe = MonochromatorPipeline(db_path=":memory:")
            try:
                for idx in range(history_batches):
                    seed = CrystalTelemetryFrame(
                        f"hist-{history_batches}-seed-{idx}", "BL-HIST", "DCM-A",
                        1_000 + idx, 142500.0, 18.4, 315.0, 12.5,
                        0.02, -0.01, optics_version=idx,
                    )
                    probe.commit_batch(
                        PacketSliceRequest(
                            "BL-HIST", f"hist-b-{history_batches}-{idx}", 10**12, (seed,), idx
                        ),
                        microbatch_size=1,
                    )
                scan = tuple(
                    CrystalTelemetryFrame(
                        f"scan-{history_batches}-{j}", "BL-HIST", f"DCM-{chr(65 + j % 2)}",
                        2_000 + j, 142500.0 + j * 1e-6, 18.4, 315.0, 12.5,
                        0.04 + (j % 3) * 0.001, -0.01, optics_version=history_batches,
                    )
                    for j in range(scan_frames)
                )
                t0 = time.perf_counter()
                result = probe.commit_batch(
                    PacketSliceRequest(
                        "BL-HIST", f"scan-{history_batches}", 10**12, scan, history_batches
                    ),
                    microbatch_size=microbatch_size,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                recompute = probe.recompute_beamline("BL-HIST")
                samples.append({
                    "history_batches": history_batches,
                    "scan_frames": scan_frames,
                    "commit_latency_ms": round(elapsed_ms, 3),
                    "head_optics_version": result["head_optics_version"],
                    "recompute_consistent": recompute["consistent"],
                })
            finally:
                probe.close()
        base_ms = max(samples[0]["commit_latency_ms"], 1e-9) if samples else 1e-9
        for sample in samples:
            sample["latency_vs_empty_ratio"] = round(sample["commit_latency_ms"] / base_ms, 3)
        max_ratio = max((s["latency_vs_empty_ratio"] for s in samples), default=1.0)
        return {
            "mode": "history-scaling",
            "history_sizes": list(history_sizes),
            "samples": samples,
            "max_latency_ratio": max_ratio,
            "latency_history_ok": (
                max_ratio <= 5.0 and all(s["recompute_consistent"] for s in samples)
            ),
        }

    def run_two_mirror_protection_drill(self) -> dict[str, Any]:
        """Two-mirror DCM fault detection, mirror isolation, and survivor invariance."""

        def frame(fid: str, mirror_key: str, **over: Any) -> CrystalTelemetryFrame:
            payload: dict[str, Any] = {
                "frame_id": fid, "beamline_id": "BL07-DCM", "mirror_key": mirror_key,
                "ring_cycle_ns": 1_700_000_100_000, "bragg_urad": 142500.1,
                "ln2_flow_lpm": 18.4, "heat_load_w": 315.0, "photon_flux_log": 12.5,
                "grad_pitch": 0.04, "grad_roll": -0.01, "optics_version": 0,
            }
            payload.update(over)
            return CrystalTelemetryFrame(**payload)

        scenarios = {
            "ring_current_flux_drop": (
                (frame("g-a", "DCM-A"), frame("g-b", "DCM-B", photon_flux_log=1.8, grad_pitch=0.05)),
                (frame("g-a", "DCM-A"),),
            ),
            "ln2_cutoff": (
                (frame("l-a", "DCM-A"), frame(
                    "l-b", "DCM-B", ln2_flow_lpm=0.4, heat_load_w=880.0,
                    photon_flux_log=3.1, grad_pitch=30.0, grad_roll=-22.0)),
                (frame("l-a", "DCM-A"),),
            ),
            "heat_load_surge": (
                (frame("h-a", "DCM-A"), frame(
                    "h-b", "DCM-B", heat_load_w=1180.0, photon_flux_log=8.0,
                    grad_pitch=12.0, grad_roll=9.0)),
                (frame("h-a", "DCM-A"),),
            ),
        }
        scenario_reports: list[dict[str, Any]] = []
        all_passed = True
        for name, (fault_frames, clean_frames) in scenarios.items():
            bad_pipe = MonochromatorPipeline(db_path=":memory:")
            clean_pipe = MonochromatorPipeline(db_path=":memory:")
            try:
                bad = bad_pipe.commit_batch(
                    PacketSliceRequest("BL07-DCM", f"drill-{name}-bad", 1_700_000_200_000, fault_frames, 0),
                    microbatch_size=4,
                )
                clean = clean_pipe.commit_batch(
                    PacketSliceRequest("BL07-DCM", f"drill-{name}-clean", 1_700_000_200_000, clean_frames, 0),
                    microbatch_size=4,
                )
                isolated = list(bad["quarantined_mirrors"]) == ["DCM-B"]
                pitch_match = (
                    bad["step_receipt"]["new_pitch_offset_urad"]
                    == clean["step_receipt"]["new_pitch_offset_urad"]
                )
                roll_match = (
                    bad["step_receipt"]["new_roll_offset_urad"]
                    == clean["step_receipt"]["new_roll_offset_urad"]
                )
                digest_match = bad["canonical_digest"] == clean["canonical_digest"]
                survivor_count_ok = bad["active_frames"] == 1 and clean["active_frames"] == 1
                ok = isolated and pitch_match and roll_match and digest_match and survivor_count_ok
                all_passed = all_passed and ok
                scenario_reports.append({
                    "scenario": name, "passed": ok,
                    "quarantined_mirrors": bad["quarantined_mirrors"],
                    "protection_scope": bad["protection_scope"],
                    "pitch_offset_matches_clean": pitch_match,
                    "roll_offset_matches_clean": roll_match,
                    "canonical_digest_matches_clean": digest_match,
                    "survivor_active_frames": bad["active_frames"],
                })
            finally:
                bad_pipe.close()
                clean_pipe.close()

        # Cross-beamline field-condition scope adjudication on one shared arbiter.
        scope_pipe = MonochromatorPipeline(db_path=":memory:")
        scope_report: dict[str, Any] = {}
        try:
            bl14_healthy = (
                frame("s14-h1", "DCM-A", beamline_id="BL14-ID", ring_cycle_ns=1_700_000_400_000,
                      photon_flux_log=14.12, ln2_flow_lpm=21.15, heat_load_w=480.2, optics_version=0),
                frame("s14-h2", "DCM-B", beamline_id="BL14-ID", ring_cycle_ns=1_700_000_400_000,
                      photon_flux_log=14.16, ln2_flow_lpm=21.12, heat_load_w=481.5, optics_version=0),
            )
            healthy_res = scope_pipe.commit_batch(
                PacketSliceRequest("BL14-ID", "scope-bl14-healthy", 1_700_000_500_000, bl14_healthy, 0),
            )
            bl07_ring = (
                frame("s07-r1", "DCM-A", ring_cycle_ns=1_700_000_100_000, photon_flux_log=2.0),
                frame("s07-r2", "DCM-B", ring_cycle_ns=1_700_000_100_000, photon_flux_log=1.8),
            )
            bl07_ring_res = scope_pipe.commit_batch(
                PacketSliceRequest("BL07-DCM", "scope-bl07-ring", 1_700_000_200_000, bl07_ring, 0),
            )
            bl14_ring = (
                frame("s14-r1", "DCM-A", beamline_id="BL14-ID", ring_cycle_ns=1_700_000_100_500,
                      photon_flux_log=2.2, ln2_flow_lpm=21.15, heat_load_w=480.2, optics_version=1),
                frame("s14-r2", "DCM-B", beamline_id="BL14-ID", ring_cycle_ns=1_700_000_100_500,
                      photon_flux_log=1.9, ln2_flow_lpm=21.12, heat_load_w=481.5, optics_version=1),
            )
            bl14_ring_res = scope_pipe.commit_batch(
                PacketSliceRequest("BL14-ID", "scope-bl14-ring", 1_700_000_500_000, bl14_ring, 1),
            )
            bl14_local = (
                frame("s14-l1", "DCM-A", beamline_id="BL14-ID", ring_cycle_ns=1_700_000_600_000,
                      photon_flux_log=14.12, ln2_flow_lpm=21.15, heat_load_w=480.2, optics_version=2),
                frame("s14-l2", "DCM-B", beamline_id="BL14-ID", ring_cycle_ns=1_700_000_600_000,
                      photon_flux_log=3.0, ln2_flow_lpm=0.2, heat_load_w=900.0,
                      grad_pitch=20.0, grad_roll=-15.0, optics_version=2),
            )
            local_res = scope_pipe.commit_batch(
                PacketSliceRequest("BL14-ID", "scope-bl14-local", 1_700_000_700_000, bl14_local, 2),
            )
            healthy_ok = (
                healthy_res["protection_scope"] == ProtectionScope.UNRESOLVED
                and not healthy_res["field_alarms"]
                and not healthy_res["quarantined_mirrors"]
            )
            shared_ok = (
                not bl07_ring_res["quarantined_mirrors"]
                and not bl14_ring_res["quarantined_mirrors"]
                and bl07_ring_res["protection_scope"] == ProtectionScope.BEAMLINE_LOCAL
                and bl14_ring_res["protection_scope"] == ProtectionScope.RING_SHARED
                and bl14_ring_res["field_protection"]["cross_beamline_correlated"] is True
            )
            local_ok = (
                local_res["protection_scope"] == ProtectionScope.MIRROR_LOCAL
                and list(local_res["quarantined_mirrors"]) == ["DCM-B"]
            )
            scope_report = {
                "passed": healthy_ok and shared_ok and local_ok,
                "bl14_healthy_scope": healthy_res["protection_scope"],
                "bl07_ring_scope": bl07_ring_res["protection_scope"],
                "bl14_ring_scope": bl14_ring_res["protection_scope"],
                "ring_cross_beamline_correlated": bl14_ring_res["field_protection"]["cross_beamline_correlated"],
                "bl14_local_fault_scope": local_res["protection_scope"],
                "bl14_local_quarantined": local_res["quarantined_mirrors"],
            }
            all_passed = all_passed and scope_report["passed"]
        finally:
            scope_pipe.close()

        return {"passed": all_passed, "scenarios": scenario_reports, "cross_beamline_scope": scope_report}

    def run_concurrency_drill(self, *, duration_seconds: float = 0.2) -> dict[str, Any]:
        """Concurrent rollback vs late old-epoch commits; stale results must be blocked."""
        pipe = MonochromatorPipeline(db_path=":memory:")
        try:
            base_frame = CrystalTelemetryFrame(
                "race-base-f", "BL-RACE", "DCM-A", 1_000, 142500.0, 18.4, 315.0, 12.5,
                0.04, -0.01, optics_version=0,
            )
            base = pipe.commit_batch(
                PacketSliceRequest("BL-RACE", "race-base", 10**12, (base_frame,), 0),
                microbatch_size=1,
            )
            v0 = int(base["optics_version"])
            stop = threading.Event()
            counters = {"attempts": 0, "blocked": 0, "committed": 0, "unexpected": 0}
            counter_lock = threading.Lock()

            def late_worker(wid: int) -> None:
                idx = 0
                while not stop.is_set():
                    idx += 1
                    key = f"race-late-{wid}-{idx}"
                    late_frame = CrystalTelemetryFrame(
                        f"{key}-f", "BL-RACE", "DCM-A", 2_000 + idx,
                        142500.0, 18.4, 315.0, 12.5, 0.04, -0.01, optics_version=v0,
                    )
                    try:
                        pipe.commit_batch(
                            PacketSliceRequest("BL-RACE", key, 10**12, (late_frame,), v0),
                            microbatch_size=1,
                        )
                        with counter_lock:
                            counters["attempts"] += 1
                            counters["committed"] += 1
                    except (OpticsVersionMismatchError, OptimisticConcurrencyError):
                        with counter_lock:
                            counters["attempts"] += 1
                            counters["blocked"] += 1
                    except Exception:  # noqa: BLE001 - drill must surface any other failure
                        with counter_lock:
                            counters["attempts"] += 1
                            counters["unexpected"] += 1

            workers = [threading.Thread(target=late_worker, args=(wid,), daemon=True) for wid in range(6)]
            for thread in workers:
                thread.start()
            rollbacks = 0
            deadline = time.perf_counter() + duration_seconds
            while time.perf_counter() < deadline:
                pipe.rollback_beamline("BL-RACE", v0)
                rollbacks += 1
                time.sleep(0.005)
            stop.set()
            for thread in workers:
                thread.join(timeout=5.0)

            snapshot = pipe.get_revisions("BL-RACE")
            active_late = [
                str(c["batch_key"]) for c in snapshot["commits"]
                if not c["retracted"] and str(c["batch_key"]).startswith("race-late-")
            ]
            final_blocked = False
            try:
                pipe.commit_batch(
                    PacketSliceRequest(
                        "BL-RACE", "race-final-stale", 10**12,
                        (CrystalTelemetryFrame(
                            "race-final-f", "BL-RACE", "DCM-A", 9_999,
                            142500.0, 18.4, 315.0, 12.5, 0.04, -0.01, optics_version=v0,
                        ),),
                        v0,
                    )
                )
            except (OpticsVersionMismatchError, OptimisticConcurrencyError):
                final_blocked = True

            passed = counters["unexpected"] == 0 and not active_late and final_blocked
            return {
                "passed": passed,
                "workers": len(workers),
                "rollbacks": rollbacks,
                **counters,
                "final_head_version": snapshot["current_optics_version"],
                "active_late_commits": active_late,
                "final_stale_blocked": final_blocked,
                "note": "late commits that won the lock before a rollback are invalidated by it",
            }
        finally:
            pipe.close()

    def run_consistency_recompute_drill(self) -> dict[str, Any]:
        """Shard vs whole parity plus middle-retraction/rollback recompute consistency."""
        cfg = SyntheticDatasetConfig(beamline_id="BL-CONS", frame_count=48, seed=4242)
        frames, cutoff_ns = generate_crystal_frames(cfg)

        whole_pipe = MonochromatorPipeline(db_path=":memory:")
        shard_pipe = MonochromatorPipeline(db_path=":memory:")
        try:
            whole = whole_pipe.commit_batch(
                PacketSliceRequest(cfg.beamline_id, "cons-whole", cutoff_ns, frames, 0),
                microbatch_size=100_000,
            )
            sharded = shard_pipe.commit_batch(
                PacketSliceRequest(cfg.beamline_id, "cons-shard", cutoff_ns, frames, 0),
                microbatch_size=3,
            )
            schedule_bit_match = (
                whole["step_receipt"]["new_pitch_offset_urad"]
                == sharded["step_receipt"]["new_pitch_offset_urad"]
                and whole["step_receipt"]["new_roll_offset_urad"]
                == sharded["step_receipt"]["new_roll_offset_urad"]
                and whole["canonical_digest"] == sharded["canonical_digest"]
            )
        finally:
            whole_pipe.close()
            shard_pipe.close()

        seq_pipe = MonochromatorPipeline(db_path=":memory:")
        ref_pipe = MonochromatorPipeline(db_path=":memory:")
        try:
            groups = (frames[:16], frames[16:32], frames[32:])
            r1 = seq_pipe.commit_batch(
                PacketSliceRequest(cfg.beamline_id, "cons-b1", cutoff_ns, groups[0], 0)
            )
            v1 = int(r1["optics_version"])
            g2_v1 = tuple(self._frame_with_version(f, v1) for f in groups[1])
            r2 = seq_pipe.commit_batch(
                PacketSliceRequest(cfg.beamline_id, "cons-b2", cutoff_ns, g2_v1, v1)
            )
            v2 = int(r2["optics_version"])
            g3_v2 = tuple(self._frame_with_version(f, v2) for f in groups[2])
            r3 = seq_pipe.commit_batch(
                PacketSliceRequest(cfg.beamline_id, "cons-b3", cutoff_ns, g3_v2, v2)
            )

            # Reference surviving sequence: b1 then b3 (b2 retracted from the middle).
            ref_r1 = ref_pipe.commit_batch(
                PacketSliceRequest(cfg.beamline_id, "ref-b1", cutoff_ns, groups[0], 0)
            )
            ref_v1 = int(ref_r1["optics_version"])
            ref_g3 = tuple(self._frame_with_version(f, ref_v1) for f in groups[2])
            ref_r3 = ref_pipe.commit_batch(
                PacketSliceRequest(cfg.beamline_id, "ref-b3", cutoff_ns, ref_g3, ref_v1)
            )

            retract_res = seq_pipe.retract_batch(cfg.beamline_id, "cons-b2")
            recompute_after_retract = seq_pipe.recompute_beamline(cfg.beamline_id)
            retract_vs_ref_pitch = abs(
                retract_res["recomputed_pitch_urad"]
                - ref_r3["step_receipt"]["new_pitch_offset_urad"]
            )
            retract_vs_ref_roll = abs(
                retract_res["recomputed_roll_urad"]
                - ref_r3["step_receipt"]["new_roll_offset_urad"]
            )

            rb = seq_pipe.rollback_beamline(cfg.beamline_id, v1)
            recompute_after_rollback = seq_pipe.recompute_beamline(cfg.beamline_id)
            rollback_restoration_error = abs(
                rb["restored_pitch_urad"] - r1["revision"]["pitch_offset_urad"]
            )

            passed = (
                schedule_bit_match
                and recompute_after_retract["consistent"]
                and retract_vs_ref_pitch <= 1e-12
                and retract_vs_ref_roll <= 1e-12
                and recompute_after_rollback["consistent"]
                and rollback_restoration_error <= 1e-12
                and rb["restored_pitch_urad"] == r1["revision"]["pitch_offset_urad"]
            )
            return {
                "passed": passed,
                "shard_vs_whole_bit_match": schedule_bit_match,
                "middle_retraction": {
                    "retracted_batch_key": "cons-b2",
                    "new_optics_version": retract_res["new_optics_version"],
                    "recompute_consistent_with_head": recompute_after_retract["consistent"],
                    "pitch_error_vs_survivor_replay": retract_vs_ref_pitch,
                    "roll_error_vs_survivor_replay": retract_vs_ref_roll,
                },
                "rollback_recompute": {
                    "rolled_back_to": v1,
                    "new_fenced_version": rb["new_optics_version"],
                    "restoration_error": rollback_restoration_error,
                    "recompute_consistent_with_head": recompute_after_rollback["consistent"],
                },
            }
        finally:
            seq_pipe.close()
            ref_pipe.close()

    def run_history_bound_drill(self) -> dict[str, Any]:
        """Bounded field registry state plus flat commit latency vs history."""
        registry = FieldConditionRegistry(event_window_max=128)
        for idx in range(20_000):
            beamline_id = f"BL{idx % 3:02d}"
            registry.observe_channel_values(beamline_id, "ln2_flow_lpm", [18.4 + (idx % 7) * 0.01])
            registry.observe_channel_values(beamline_id, "heat_load_w", [315.0 + (idx % 11)])
            registry.record_anomalies((
                FieldAnomaly(
                    beamline_id=beamline_id, mirror_key=f"DCM-{chr(65 + idx % 2)}",
                    channel="photon_flux_log", kind=KIND_RING_FLUX_COLLAPSE,
                    observed=2.0, reference=12.5, ratio=0.16,
                    ring_cycle_ns=1_700_000_000_000 + idx,
                ),
            ))
        event_log_len = len(registry.event_log)
        retained_state_count = registry.retained_state_count()
        registry_bounded = event_log_len <= 128 and retained_state_count <= 3 * 2 + 128
        scaling = self.run_history_scaling_probe(history_sizes=(0, 32, 128), scan_frames=128)
        passed = bool(registry_bounded and scaling["latency_history_ok"])
        return {
            "passed": passed,
            "fed_windows": 20_000,
            "event_log_len": event_log_len,
            "retained_state_count": retained_state_count,
            "registry_bounded": registry_bounded,
            "history_scaling": scaling,
        }

    def run_fault_replay(self) -> dict[str, Any]:
        """Run schedule parity checks plus stale-version, retraction, and rollback drills."""
        cfg = SyntheticDatasetConfig(
            beamline_id="BL07-FAULT", frame_count=64, seed=9809,
            include_padding=True, include_future_frames=True,
        )
        frames, cutoff_ns = generate_crystal_frames(cfg)
        parity_report = self._parity.run_parity_probe(cfg.beamline_id, frames, cutoff_ns)

        fault_pipe = MonochromatorPipeline(db_path=":memory:")
        try:
            half = len(frames) // 2
            r1 = fault_pipe.commit_batch(
                PacketSliceRequest(cfg.beamline_id, "fault-b1", cutoff_ns, frames[:half], 0)
            )
            v1 = r1["optics_version"]
            frames_v1 = tuple(CrystalTelemetryFrame(**{**f.to_dict(), "optics_version": v1}) for f in frames[half:])
            r2 = fault_pipe.commit_batch(
                PacketSliceRequest(cfg.beamline_id, "fault-b2", cutoff_ns, frames_v1, v1)
            )
            v2 = r2["optics_version"]

            retract_res = fault_pipe.retract_batch(cfg.beamline_id, "fault-b2")
            retract_err = abs(retract_res["recomputed_pitch_urad"] - r1["revision"]["pitch_offset_urad"])
            rb_res = fault_pipe.rollback_beamline(cfg.beamline_id, v1)

            blocked_fence = blocked_sched = blocked_ledger = False
            try:
                fault_pipe._fence.evaluate_mirrors(
                    cfg.beamline_id, frames[:4],
                    expected_optics_version=rb_res["new_optics_version"], strict_version=True,
                )
            except StaleOpticsVersionError:
                blocked_fence = True
            try:
                fault_pipe._scheduler.assert_optics_version(fault_pipe.get_accumulator_state(cfg.beamline_id), v2)
            except OpticsVersionMismatchError:
                blocked_sched = True
            try:
                fault_pipe.commit_batch(
                    PacketSliceRequest(cfg.beamline_id, "fault-stale-b3", cutoff_ns, frames_v1, v2)
                )
            except (OpticsVersionMismatchError, OptimisticConcurrencyError):
                blocked_ledger = True

            all_ok = (
                parity_report.all_matched and retract_err <= 1e-12
                and blocked_fence and blocked_sched and blocked_ledger
            )
            two_mirror_drill = self.run_two_mirror_protection_drill()
            concurrency_drill = self.run_concurrency_drill()
            consistency_drill = self.run_consistency_recompute_drill()
            history_drill = self.run_history_bound_drill()
            all_ok = (
                all_ok
                and two_mirror_drill["passed"]
                and concurrency_drill["passed"]
                and consistency_drill["passed"]
                and history_drill["passed"]
            )
            return {
                "mode": "fault-replay", "all_passed": all_ok,
                "parity_probe": parity_report.to_dict(),
                "retraction_drill": {
                    "retracted_batch_key": "fault-b2",
                    "new_optics_version": retract_res["new_optics_version"],
                    "pitch_restoration_error": retract_err,
                },
                "rollback_isolation_drill": {
                    "rolled_back_to": v1, "new_fenced_version": rb_res["new_optics_version"],
                    "stale_blocked_fence": blocked_fence, "stale_blocked_scheduler": blocked_sched,
                    "stale_blocked_ledger": blocked_ledger,
                },
                "two_mirror_protection_drill": two_mirror_drill,
                "concurrency_drill": concurrency_drill,
                "consistency_recompute_drill": consistency_drill,
                "history_bound_drill": history_drill,
            }
        finally:
            fault_pipe.close()
