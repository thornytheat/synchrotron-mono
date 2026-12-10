"""Contracts for compensated pair accumulation and mirror shard folding."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class CompensatedPair:
    """Error-free primary (hi, lo) pair with compressed exact residual tail."""

    hi: float = 0.0
    lo: float = 0.0
    residuals: tuple[float, ...] = ()

    @property
    def total(self) -> float:
        if not self.residuals:
            return math.fsum((self.hi, self.lo))
        return math.fsum((self.hi, self.lo, *self.residuals))

    def to_dict(self) -> dict[str, Any]:
        return {"hi": self.hi, "lo": self.lo, "total": self.total, "residual_terms": len(self.residuals)}


@dataclass(frozen=True, slots=True)
class WeightedGradientItem:
    frame_id: str
    mirror_key: str
    grad_pitch: float
    grad_roll: float
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class MirrorReductionBucket:
    mirror_key: str
    active_count: int
    retracted_count: int
    pitch_pair: CompensatedPair
    roll_pair: CompensatedPair
    weight_pair: CompensatedPair

    @property
    def weighted_pitch_mean(self) -> float:
        w = self.weight_pair.total
        return 0.0 if w == 0.0 else self.pitch_pair.total / w

    @property
    def weighted_roll_mean(self) -> float:
        w = self.weight_pair.total
        return 0.0 if w == 0.0 else self.roll_pair.total / w

    def to_dict(self) -> dict[str, Any]:
        return {
            "mirror_key": self.mirror_key, "active_count": self.active_count,
            "retracted_count": self.retracted_count, "pitch_sum": self.pitch_pair.total,
            "roll_sum": self.roll_pair.total, "weight_sum": self.weight_pair.total,
            "weighted_pitch_mean": self.weighted_pitch_mean, "weighted_roll_mean": self.weighted_roll_mean,
        }


@dataclass(frozen=True, slots=True)
class FoldedBeamlineResult:
    beamline_id: str
    total_active: int
    total_retracted: int
    pitch_total: CompensatedPair
    roll_total: CompensatedPair
    weight_total: CompensatedPair
    weighted_pitch_mean: float
    weighted_roll_mean: float
    mirror_buckets: tuple[MirrorReductionBucket, ...]
    canonical_digest: str
