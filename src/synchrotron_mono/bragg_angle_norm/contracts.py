"""Contracts for shifted centered-moment Bragg angle normalization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class BraggNormConfig:
    """Configuration thresholds for variance guards and flux confidence scaling."""

    variance_eps: float = 1e-18
    flux_temperature: float = 1.0
    min_confidence: float = 1e-6
    ddof: int = 0


@dataclass(frozen=True, slots=True)
class ChannelMomentState:
    """Shift-anchored centered moments immune to large-baseline cancellation."""

    channel_name: str
    count: int
    anchor_offset: float
    shifted_mean: float
    m2_sum: float
    min_value: float
    max_value: float

    @property
    def mean(self) -> float:
        if self.count == 0:
            return 0.0
        return self.anchor_offset + self.shifted_mean

    def variance(self, ddof: int = 0) -> float:
        denom = self.count - ddof
        if denom <= 0:
            return 0.0
        return max(0.0, self.m2_sum / float(denom))

    def stddev(self, ddof: int = 0) -> float:
        return math.sqrt(self.variance(ddof=ddof))

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_name": self.channel_name,
            "count": self.count,
            "anchor_offset": self.anchor_offset,
            "shifted_mean": self.shifted_mean,
            "mean": self.mean,
            "variance": self.variance(),
            "stddev": self.stddev(),
            "min_value": self.min_value,
            "max_value": self.max_value,
        }


@dataclass(frozen=True, slots=True)
class NormalizedFrameMetrics:
    """Per-frame standardized crystal channels and flux-calibrated weight."""

    frame_id: str
    mirror_key: str
    z_bragg: float
    z_ln2: float
    z_heat: float
    flux_confidence: float
    effective_weight: float


@dataclass(frozen=True, slots=True)
class BraggNormalizationReport:
    """Aggregated moment summary and per-frame standardized vectors."""

    beamline_id: str
    active_count: int
    empty_beam: bool
    bragg_moment: ChannelMomentState
    ln2_moment: ChannelMomentState
    heat_moment: ChannelMomentState
    zero_variance_channels: tuple[str, ...]
    normalized_frames: tuple[NormalizedFrameMetrics, ...]
    flux_shift_anchor: float
