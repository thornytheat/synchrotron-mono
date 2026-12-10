"""Contracts for photon flux drift fencing and mirror quarantine decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class StaleOpticsVersionError(RuntimeError):
    """Raised when telemetry frames carry an obsolete optics calibration version."""


@dataclass(frozen=True, slots=True)
class DriftFenceConfig:
    """Thresholds for outlier mirror attenuation, quarantine, and version checks."""

    attenuation_mad_z: float = 3.0
    quarantine_mad_z: float = 6.0
    min_flux_drop_delta: float = 6.0
    flux_temperature: float = 1.0
    strict_version_fence: bool = False
    mad_floor: float = 1e-6


@dataclass(frozen=True, slots=True)
class MirrorHealthAssessment:
    """Per-mirror drift evaluation, attenuation factor, and quarantine status."""

    mirror_key: str
    frame_count: int
    mean_flux_log: float
    grad_magnitude: float
    mad_zscore: float
    attenuation_factor: float
    raw_flux_weight: float
    final_weight: float
    quarantined: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mirror_key": self.mirror_key,
            "frame_count": self.frame_count,
            "mean_flux_log": self.mean_flux_log,
            "grad_magnitude": self.grad_magnitude,
            "mad_zscore": self.mad_zscore,
            "attenuation_factor": self.attenuation_factor,
            "raw_flux_weight": self.raw_flux_weight,
            "final_weight": self.final_weight,
            "quarantined": self.quarantined,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class DriftFenceDecision:
    """Final per-mirror weights and quarantine verdicts for one calibration batch."""

    beamline_id: str
    expected_optics_version: int
    accepted_weights: dict[str, float]
    quarantined_mirrors: tuple[str, ...]
    attenuated_mirrors: tuple[str, ...]
    assessments: tuple[MirrorHealthAssessment, ...]
    rejected_stale_count: int
    accepted_frame_ids: tuple[str, ...]
    flux_shift_anchor: float
