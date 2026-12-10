"""Contracts for synchrotron invariance verification and memory benchmarking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class SyntheticDatasetConfig:
    beamline_id: str = "BL07-DCM"
    frame_count: int = 120
    mirror_keys: tuple[str, ...] = ("DCM-A", "DCM-B", "VFM-A", "HFM-B")
    seed: int = 202611
    bragg_baseline_urad: float = 142500.0
    optics_version: int = 0
    include_padding: bool = False
    include_future_frames: bool = False


@dataclass(frozen=True, slots=True)
class ParityScenarioResult:
    mode: str
    active_count: int
    weighted_pitch: float
    weighted_roll: float
    step_pitch_offset: float
    step_roll_offset: float
    pitch_delta_vs_ref: float
    roll_delta_vs_ref: float
    canonical_digest: str
    matched: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ParityProbeReport:
    beamline_id: str
    reference_mode: str
    tolerance: float
    all_matched: bool
    max_abs_error: float
    retraction_pitch_residual: float
    retraction_roll_residual: float
    scenarios: tuple[ParityScenarioResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "beamline_id": self.beamline_id,
            "reference_mode": self.reference_mode,
            "tolerance": self.tolerance,
            "all_matched": self.all_matched,
            "max_abs_error": self.max_abs_error,
            "retraction_pitch_residual": self.retraction_pitch_residual,
            "retraction_roll_residual": self.retraction_roll_residual,
            "scenarios": [item.to_dict() for item in self.scenarios],
        }


@dataclass(frozen=True, slots=True)
class MemoryBenchResult:
    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_s: float
    p95_ms: float
    peak_memory_kb: float
    bytes_per_item: float
    scale_ratio_2x: float
    linear_memory_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
