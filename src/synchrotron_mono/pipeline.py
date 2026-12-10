"""End-to-end synchrotron monochromator calibration pipeline orchestration."""

from __future__ import annotations

import json
import threading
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
    PhotonDriftFenceService,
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

    def close(self) -> None:
        self._ledger.close()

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
    ) -> dict[str, Any]:
        """Execute full numerical alignment and commit one idempotent calibration batch."""
        with self._lock:
            packet_slice = self._slicer.slice_packet(request)
            norm_report = self._aligner.align_slice(packet_slice)
            fence_decision = self._fence.evaluate_mirrors(
                request.beamline_id, packet_slice.active_frames,
                expected_optics_version=request.expected_optics_version, strict_version=strict_version,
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
            existing_keys = {c.batch_key for c in self._ledger.list_commits(request.beamline_id)}

            if request.batch_key not in existing_keys:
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
                "active_frames": folded.total_active,
                "excluded_future_count": packet_slice.excluded_future_count,
                "excluded_masked_count": packet_slice.excluded_masked_count,
                "rejected_stale_count": fence_decision.rejected_stale_count,
                "quarantined_mirrors": list(fence_decision.quarantined_mirrors),
                "attenuated_mirrors": list(fence_decision.attenuated_mirrors),
                "zero_variance_channels": list(norm_report.zero_variance_channels),
                "canonical_digest": folded.canonical_digest,
                "revision": outcome.revision.to_dict(), "step_receipt": receipt.to_dict(),
            }

    def retract_batch(self, beamline_id: str, batch_key: str) -> dict[str, Any]:
        """Retract a committed batch and fence downstream accumulators at a new epoch."""
        with self._lock:
            outcome = self._ledger.retract_commit(beamline_id, batch_key)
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
            }
        finally:
            fault_pipe.close()
