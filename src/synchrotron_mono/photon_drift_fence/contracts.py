"""Contracts for photon flux drift fencing and mirror quarantine decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from synchrotron_mono.photon_drift_fence.field_conditions import (
    FieldAlarm,
    ProtectionScopeDecision,
)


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
    # --- Field-condition protection (two-mirror DCM hardening) ---
    # Legacy median/MAD cross-mirror rules require at least three mirrors; with
    # only the two DCM crystals online the physical-channel rules below still
    # detect ring-current collapse, LN2 cutoff, and heat-load surge.
    field_detection_enabled: bool = True
    # LN2 cryo flow (L/min): hard absolute cutoff guard and peer/profile ratio.
    ln2_cutoff_abs_lpm: float = 5.0
    ln2_collapse_ratio: float = 0.45
    # White-beam heat load (W): hard absolute surge guard and peer/profile ratio.
    heat_surge_abs_w: float = 700.0
    heat_surge_ratio: float = 1.5
    # Mean log-flux at/below this level is itself a collapse signature.
    flux_collapse_abs_log: float = 6.0
    # Peer-relative log-flux drop for the degenerate two-mirror case.
    flux_drop_peer_delta_n2: float = 5.0
    # Optional ring current (mA) collapse ratio versus the healthy reference.
    ring_current_drop_ratio: float = 0.5
    # Two-mirror gradient glitch guard (raw 2D grad magnitude).
    two_mirror_grad_abs_norm: float = 1.0
    two_mirror_grad_peer_ratio: float = 20.0
    # Correlation window (in ring_cycle_ns) for cross-beamline shared-ring events.
    ring_correlation_cycles_ns: int = 2_000_000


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
    anomaly_channels: tuple[str, ...] = ()
    field_zscore: float = 0.0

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
            "anomaly_channels": list(self.anomaly_channels),
            "field_zscore": self.field_zscore,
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
    protection_scope: str = "unresolved"
    field_alarms: tuple[FieldAlarm, ...] = ()
    scope_decision: ProtectionScopeDecision | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "beamline_id": self.beamline_id,
            "expected_optics_version": self.expected_optics_version,
            "accepted_weights": dict(self.accepted_weights),
            "quarantined_mirrors": list(self.quarantined_mirrors),
            "attenuated_mirrors": list(self.attenuated_mirrors),
            "assessments": [item.to_dict() for item in self.assessments],
            "rejected_stale_count": self.rejected_stale_count,
            "accepted_frame_ids": list(self.accepted_frame_ids),
            "flux_shift_anchor": self.flux_shift_anchor,
            "protection_scope": self.protection_scope,
            "field_alarms": [item.to_dict() for item in self.field_alarms],
            "scope_decision": None if self.scope_decision is None else self.scope_decision.to_dict(),
        }
