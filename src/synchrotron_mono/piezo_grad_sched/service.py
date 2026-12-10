"""Piezo thermal-drift gradient accumulation, L2 clipping, and version fencing."""

from __future__ import annotations

import math
from typing import Iterable

from synchrotron_mono.mirror_shard_fold.contracts import (
    CompensatedPair,
    FoldedBeamlineResult,
)
from synchrotron_mono.mirror_shard_fold.service import (
    fold_pair_value,
    merge_compensated_pairs,
)
from synchrotron_mono.piezo_grad_sched.contracts import (
    OpticsVersionMismatchError,
    PiezoAccumulatorState,
    PiezoStepConfig,
    PiezoStepReceipt,
)


def compute_injection_decay_lr(step_index: int, config: PiezoStepConfig) -> float:
    """Compute monotonic inverse-decay learning rate across storage-ring cycles."""
    if step_index < 0:
        raise ValueError("step_index must be non-negative")
    if config.base_lr <= 0.0 or config.min_lr < 0.0 or config.decay_rate < 0.0:
        raise ValueError("invalid learning-rate schedule parameters")
    return max(config.min_lr, config.base_lr / (1.0 + config.decay_rate * float(step_index)))


def clip_gradient_l2(
    grad_pitch: float,
    grad_roll: float,
    max_grad_norm: float,
) -> tuple[float, float, float, float, bool]:
    """Clip 2D piezo gradient vector by L2 norm while safeguarding zero norm."""
    if max_grad_norm <= 0.0:
        raise ValueError("max_grad_norm must be positive")
    if not (math.isfinite(grad_pitch) and math.isfinite(grad_roll)):
        raise ValueError("gradient components must be finite")
    raw_norm = math.hypot(grad_pitch, grad_roll)
    if raw_norm == 0.0 or raw_norm <= max_grad_norm:
        return grad_pitch, grad_roll, raw_norm, raw_norm, False
    scale = max_grad_norm / raw_norm
    cp, cr = grad_pitch * scale, grad_roll * scale
    return cp, cr, raw_norm, math.hypot(cp, cr), True


class PiezoGradientScheduler:
    """Batch-invariant piezo drift accumulator with version fencing and clipping."""

    def __init__(self, config: PiezoStepConfig | None = None) -> None:
        self._config = config or PiezoStepConfig()

    @property
    def config(self) -> PiezoStepConfig:
        return self._config

    def initial_state(
        self,
        beamline_id: str,
        *,
        optics_version: int = 0,
        pitch_offset_urad: float = 0.0,
        roll_offset_urad: float = 0.0,
        step_index: int = 0,
    ) -> PiezoAccumulatorState:
        return PiezoAccumulatorState(
            beamline_id=beamline_id, optics_version=optics_version,
            step_index=step_index, pitch_offset_urad=float(pitch_offset_urad),
            roll_offset_urad=float(roll_offset_urad),
        )

    def assert_optics_version(self, state: PiezoAccumulatorState, incoming_optics_version: int) -> None:
        if incoming_optics_version != state.optics_version:
            raise OpticsVersionMismatchError(
                f"beamline {state.beamline_id} fenced at optics_version={state.optics_version}, "
                f"received {incoming_optics_version}"
            )

    def accumulate_folded(
        self,
        state: PiezoAccumulatorState,
        folded: FoldedBeamlineResult,
        *,
        incoming_optics_version: int,
    ) -> PiezoAccumulatorState:
        if folded.beamline_id != state.beamline_id:
            raise ValueError(f"beamline mismatch: {state.beamline_id} vs {folded.beamline_id}")
        self.assert_optics_version(state, incoming_optics_version)
        if folded.total_active == 0 or folded.weight_total.total == 0.0:
            return state
        return PiezoAccumulatorState(
            state.beamline_id, state.optics_version, state.step_index,
            state.pitch_offset_urad, state.roll_offset_urad,
            merge_compensated_pairs(state.accum_pitch_pair, folded.pitch_total),
            merge_compensated_pairs(state.accum_roll_pair, folded.roll_total),
            merge_compensated_pairs(state.accum_weight_pair, folded.weight_total),
            state.accum_microbatches + 1, state.accum_frames + folded.total_active,
            state.velocity_pitch, state.velocity_roll,
        )

    def accumulate_scalars(
        self,
        state: PiezoAccumulatorState,
        *,
        pitch_sum: float,
        roll_sum: float,
        weight_sum: float,
        frame_count: int,
        incoming_optics_version: int,
    ) -> PiezoAccumulatorState:
        self.assert_optics_version(state, incoming_optics_version)
        if frame_count <= 0 or weight_sum <= 0.0:
            return state
        return PiezoAccumulatorState(
            state.beamline_id, state.optics_version, state.step_index,
            state.pitch_offset_urad, state.roll_offset_urad,
            fold_pair_value(state.accum_pitch_pair, pitch_sum),
            fold_pair_value(state.accum_roll_pair, roll_sum),
            fold_pair_value(state.accum_weight_pair, weight_sum),
            state.accum_microbatches + 1, state.accum_frames + frame_count,
            state.velocity_pitch, state.velocity_roll,
        )

    def apply_step(
        self,
        state: PiezoAccumulatorState,
        *,
        expected_optics_version: int,
        advance_optics_version: int | None = None,
    ) -> tuple[PiezoAccumulatorState, PiezoStepReceipt]:
        self.assert_optics_version(state, expected_optics_version)
        lr = compute_injection_decay_lr(state.step_index, self._config)
        raw_p, raw_r = state.mean_grad_pitch, state.mean_grad_roll
        clip_p, clip_r, raw_n, clip_n, was_clipped = clip_gradient_l2(
            raw_p, raw_r, self._config.max_grad_norm
        )
        beta = self._config.momentum_beta
        vel_p = beta * state.velocity_pitch + clip_p
        vel_r = beta * state.velocity_roll + clip_r
        dp, dr = -lr * vel_p, -lr * vel_r
        new_p, new_r = state.pitch_offset_urad + dp, state.roll_offset_urad + dr
        next_ver = state.optics_version + 1 if advance_optics_version is None else advance_optics_version
        next_step = state.step_index + 1

        next_state = PiezoAccumulatorState(
            state.beamline_id, next_ver, next_step, new_p, new_r,
            CompensatedPair(), CompensatedPair(), CompensatedPair(), 0, 0, vel_p, vel_r,
        )
        receipt = PiezoStepReceipt(
            state.beamline_id, next_ver, next_step, state.accum_frames, state.accum_microbatches,
            raw_p, raw_r, raw_n, clip_n, was_clipped, lr, dp, dr, new_p, new_r,
        )
        return next_state, receipt

    def reset_for_version(
        self,
        state: PiezoAccumulatorState,
        *,
        new_optics_version: int,
        restored_pitch_urad: float,
        restored_roll_urad: float,
        step_index: int = 0,
    ) -> PiezoAccumulatorState:
        if new_optics_version <= state.optics_version:
            raise OpticsVersionMismatchError(
                f"reset version {new_optics_version} must exceed current {state.optics_version}"
            )
        return PiezoAccumulatorState(
            state.beamline_id, new_optics_version, step_index,
            float(restored_pitch_urad), float(restored_roll_urad),
            CompensatedPair(), CompensatedPair(), CompensatedPair(), 0, 0, 0.0, 0.0,
        )

    def replay_microbatches(
        self,
        state: PiezoAccumulatorState,
        microbatches: Iterable[FoldedBeamlineResult],
    ) -> tuple[PiezoAccumulatorState, PiezoStepReceipt]:
        working = state
        epoch = state.optics_version
        for chunk in microbatches:
            working = self.accumulate_folded(working, chunk, incoming_optics_version=epoch)
        return self.apply_step(working, expected_optics_version=epoch)

    def replay_commit_records(
        self,
        state: PiezoAccumulatorState,
        commits: Iterable[object],
    ) -> PiezoAccumulatorState:
        """Replay persisted commit scalar aggregates in version order.

        Used by rollback/retraction recomputation so that sharded, whole-batch,
        and post-rollback trajectories are derived from the same compensated
        accumulation + single macro-step schedule.  Each commit record only needs
        the ``pitch_grad_sum``/``roll_grad_sum``/``weight_sum``/``active_frames``
        attributes (duck-typed, so the ledger layer stays decoupled).
        """
        working = state
        for commit in commits:
            working = self.accumulate_scalars(
                working,
                pitch_sum=float(getattr(commit, "pitch_grad_sum")),
                roll_sum=float(getattr(commit, "roll_grad_sum")),
                weight_sum=float(getattr(commit, "weight_sum")),
                frame_count=int(getattr(commit, "active_frames")),
                incoming_optics_version=working.optics_version,
            )
            working, _receipt = self.apply_step(
                working, expected_optics_version=working.optics_version
            )
        return working
