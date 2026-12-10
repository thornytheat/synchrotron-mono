"""Contracts for piezo-drift microbatch gradient scheduling and clipping."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from synchrotron_mono.mirror_shard_fold.contracts import CompensatedPair


class OpticsVersionMismatchError(RuntimeError):
    """Raised when a microbatch gradient targets a mismatched optics epoch."""


@dataclass(frozen=True, slots=True)
class PiezoStepConfig:
    base_lr: float = 0.25
    decay_rate: float = 0.05
    min_lr: float = 0.01
    max_grad_norm: float = 1.0
    momentum_beta: float = 0.0


@dataclass(frozen=True, slots=True)
class PiezoAccumulatorState:
    beamline_id: str
    optics_version: int
    step_index: int = 0
    pitch_offset_urad: float = 0.0
    roll_offset_urad: float = 0.0
    accum_pitch_pair: CompensatedPair = CompensatedPair()
    accum_roll_pair: CompensatedPair = CompensatedPair()
    accum_weight_pair: CompensatedPair = CompensatedPair()
    accum_microbatches: int = 0
    accum_frames: int = 0
    velocity_pitch: float = 0.0
    velocity_roll: float = 0.0

    @property
    def mean_grad_pitch(self) -> float:
        w = self.accum_weight_pair.total
        return 0.0 if w == 0.0 else self.accum_pitch_pair.total / w

    @property
    def mean_grad_roll(self) -> float:
        w = self.accum_weight_pair.total
        return 0.0 if w == 0.0 else self.accum_roll_pair.total / w

    def to_dict(self) -> dict[str, Any]:
        return {
            "beamline_id": self.beamline_id, "optics_version": self.optics_version,
            "step_index": self.step_index, "pitch_offset_urad": self.pitch_offset_urad,
            "roll_offset_urad": self.roll_offset_urad, "accum_microbatches": self.accum_microbatches,
            "accum_frames": self.accum_frames, "mean_grad_pitch": self.mean_grad_pitch,
            "mean_grad_roll": self.mean_grad_roll, "velocity_pitch": self.velocity_pitch,
            "velocity_roll": self.velocity_roll,
        }


@dataclass(frozen=True, slots=True)
class PiezoStepReceipt:
    beamline_id: str
    optics_version: int
    step_index: int
    accumulated_frames: int
    accumulated_microbatches: int
    raw_grad_pitch: float
    raw_grad_roll: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    effective_lr: float
    delta_pitch_urad: float
    delta_roll_urad: float
    new_pitch_offset_urad: float
    new_roll_offset_urad: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
