"""Data contracts for synchrotron beamline telemetry packet slicing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class PacketValidationError(ValueError):
    """Raised when an incoming telemetry packet violates structural invariants."""


_REQUIRED_FIELDS = (
    "frame_id", "beamline_id", "mirror_key", "ring_cycle_ns",
    "bragg_urad", "ln2_flow_lpm", "heat_load_w", "photon_flux_log",
    "grad_pitch", "grad_roll",
)


@dataclass(frozen=True, slots=True)
class CrystalTelemetryFrame:
    """Single synchrotron monochromator encoder and cryo-cooling sample."""

    frame_id: str
    beamline_id: str
    mirror_key: str
    ring_cycle_ns: int
    bragg_urad: float
    ln2_flow_lpm: float
    heat_load_w: float
    photon_flux_log: float
    grad_pitch: float
    grad_roll: float
    shutter_open: bool = True
    is_padding: bool = False
    sentinel_flag: bool = False
    optics_version: int = 0
    # Optional storage-ring beam-current channel (mA). Absent in legacy fixtures;
    # when present it participates in ring-current drop detection alongside flux.
    ring_current_ma: float | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CrystalTelemetryFrame:
        missing = [field for field in _REQUIRED_FIELDS if field not in payload]
        if missing:
            raise PacketValidationError(f"missing telemetry fields: {', '.join(missing)}")
        ring_current = payload.get("ring_current_ma")
        return cls(
            frame_id=str(payload["frame_id"]), beamline_id=str(payload["beamline_id"]),
            mirror_key=str(payload["mirror_key"]), ring_cycle_ns=int(payload["ring_cycle_ns"]),
            bragg_urad=float(payload["bragg_urad"]), ln2_flow_lpm=float(payload["ln2_flow_lpm"]),
            heat_load_w=float(payload["heat_load_w"]), photon_flux_log=float(payload["photon_flux_log"]),
            grad_pitch=float(payload["grad_pitch"]), grad_roll=float(payload["grad_roll"]),
            shutter_open=bool(payload.get("shutter_open", True)),
            is_padding=bool(payload.get("is_padding", False)),
            sentinel_flag=bool(payload.get("sentinel_flag", False)),
            optics_version=int(payload.get("optics_version", 0)),
            ring_current_ma=None if ring_current is None else float(ring_current),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PacketSlicePolicy:
    reject_future_cycles: bool = True
    require_matching_beamline: bool = True
    deduplicate_frame_ids: bool = True
    sentinel_bragg_abs_limit: float = 1e12


@dataclass(frozen=True, slots=True)
class PacketSliceRequest:
    beamline_id: str
    batch_key: str
    cutoff_cycle_ns: int
    frames: tuple[CrystalTelemetryFrame, ...]
    expected_optics_version: int = 0


@dataclass(frozen=True, slots=True)
class CanonicalPacketSlice:
    beamline_id: str
    batch_key: str
    cutoff_cycle_ns: int
    active_frames: tuple[CrystalTelemetryFrame, ...]
    excluded_future_count: int
    excluded_masked_count: int
    excluded_duplicate_count: int
    excluded_foreign_beamline_count: int
    mirror_keys: tuple[str, ...]
    window_min_ns: int | None
    window_max_ns: int | None
