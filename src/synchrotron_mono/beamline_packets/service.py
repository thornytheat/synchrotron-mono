"""Causal window slicing, mask isolation, and canonical mirror ordering."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from synchrotron_mono.beamline_packets.contracts import (
    CanonicalPacketSlice,
    CrystalTelemetryFrame,
    PacketSlicePolicy,
    PacketSliceRequest,
    PacketValidationError,
)


def canonical_frame_key(frame: CrystalTelemetryFrame) -> tuple[str, int, str]:
    """Return deterministic ordering key independent of network arrival order."""
    return (frame.mirror_key, frame.ring_cycle_ns, frame.frame_id)


def _has_finite_channels(frame: CrystalTelemetryFrame, bragg_limit: float) -> bool:
    vals = (
        frame.bragg_urad, frame.ln2_flow_lpm, frame.heat_load_w,
        frame.photon_flux_log, frame.grad_pitch, frame.grad_roll,
    )
    if not all(math.isfinite(v) for v in vals) or abs(frame.bragg_urad) > bragg_limit:
        return False
    if frame.ring_current_ma is not None and not math.isfinite(frame.ring_current_ma):
        return False
    return True


def is_active_frame(frame: CrystalTelemetryFrame, *, bragg_limit: float = 1e12) -> bool:
    """Check whether a telemetry frame contributes to calibration state."""
    if not frame.shutter_open or frame.is_padding or frame.sentinel_flag:
        return False
    if not frame.frame_id or not frame.mirror_key:
        return False
    return _has_finite_channels(frame, bragg_limit)


class PacketSlicerService:
    """Enforces causal injection-cycle cutoffs and zero-contribution masks."""

    def __init__(self, policy: PacketSlicePolicy | None = None) -> None:
        self._policy = policy or PacketSlicePolicy()

    @property
    def policy(self) -> PacketSlicePolicy:
        return self._policy

    def slice_packet(self, request: PacketSliceRequest) -> CanonicalPacketSlice:
        """Filter, deduplicate, and canonically sort telemetry frames."""
        if not request.beamline_id.strip():
            raise PacketValidationError("beamline_id must be non-empty")
        if not request.batch_key.strip():
            raise PacketValidationError("batch_key must be non-empty")
        if request.cutoff_cycle_ns < 0:
            raise PacketValidationError("cutoff_cycle_ns must be non-negative")

        excluded_future = excluded_masked = excluded_dup = excluded_foreign = 0
        ordered = sorted(request.frames, key=canonical_frame_key)
        seen_ids: set[str] = set()
        accepted: list[CrystalTelemetryFrame] = []

        for frame in ordered:
            if self._policy.require_matching_beamline and frame.beamline_id != request.beamline_id:
                excluded_foreign += 1
                continue
            if self._policy.reject_future_cycles and frame.ring_cycle_ns > request.cutoff_cycle_ns:
                excluded_future += 1
                continue
            if not is_active_frame(frame, bragg_limit=self._policy.sentinel_bragg_abs_limit):
                excluded_masked += 1
                continue
            if self._policy.deduplicate_frame_ids:
                if frame.frame_id in seen_ids:
                    excluded_dup += 1
                    continue
                seen_ids.add(frame.frame_id)
            accepted.append(frame)

        mirror_keys = tuple(sorted({f.mirror_key for f in accepted}))
        w_min = min((f.ring_cycle_ns for f in accepted), default=None)
        w_max = max((f.ring_cycle_ns for f in accepted), default=None)
        return CanonicalPacketSlice(
            request.beamline_id, request.batch_key, request.cutoff_cycle_ns,
            tuple(accepted), excluded_future, excluded_masked, excluded_dup,
            excluded_foreign, mirror_keys, w_min, w_max,
        )

    def partition_by_mirror(
        self,
        packet_slice: CanonicalPacketSlice,
    ) -> dict[str, tuple[CrystalTelemetryFrame, ...]]:
        buckets: dict[str, list[CrystalTelemetryFrame]] = {}
        for frame in packet_slice.active_frames:
            buckets.setdefault(frame.mirror_key, []).append(frame)
        return {key: tuple(buckets[key]) for key in sorted(buckets)}

    def split_microbatches(
        self,
        frames: Sequence[CrystalTelemetryFrame],
        microbatch_size: int,
    ) -> tuple[tuple[CrystalTelemetryFrame, ...], ...]:
        if microbatch_size <= 0:
            raise PacketValidationError("microbatch_size must be positive")
        if not frames:
            return ()
        return tuple(tuple(frames[i : i + microbatch_size]) for i in range(0, len(frames), microbatch_size))

    def merge_slices(
        self,
        slices: Iterable[CanonicalPacketSlice],
        *,
        merged_batch_key: str,
    ) -> CanonicalPacketSlice:
        slice_list = list(slices)
        if not slice_list:
            raise PacketValidationError("cannot merge empty slice sequence")
        beamline_ids = {item.beamline_id for item in slice_list}
        if len(beamline_ids) != 1:
            raise PacketValidationError("all merged slices must share one beamline_id")

        beamline_id = next(iter(beamline_ids))
        cutoff_ns = max(item.cutoff_cycle_ns for item in slice_list)
        all_frames = tuple(f for item in slice_list for f in item.active_frames)
        resliced = self.slice_packet(PacketSliceRequest(beamline_id, merged_batch_key, cutoff_ns, all_frames))
        return CanonicalPacketSlice(
            resliced.beamline_id, merged_batch_key, cutoff_ns, resliced.active_frames,
            sum(s.excluded_future_count for s in slice_list) + resliced.excluded_future_count,
            sum(s.excluded_masked_count for s in slice_list) + resliced.excluded_masked_count,
            sum(s.excluded_duplicate_count for s in slice_list) + resliced.excluded_duplicate_count,
            sum(s.excluded_foreign_beamline_count for s in slice_list) + resliced.excluded_foreign_beamline_count,
            resliced.mirror_keys, resliced.window_min_ns, resliced.window_max_ns,
        )

    def interleave_padding(
        self,
        frames: Sequence[CrystalTelemetryFrame],
        *,
        pad_every: int = 2,
    ) -> tuple[CrystalTelemetryFrame, ...]:
        if pad_every <= 0:
            raise PacketValidationError("pad_every must be positive")
        padded: list[CrystalTelemetryFrame] = []
        for idx, frame in enumerate(frames):
            padded.append(frame)
            if (idx + 1) % pad_every == 0:
                padded.append(
                    CrystalTelemetryFrame(
                        f"{frame.frame_id}-pad-{idx}", frame.beamline_id, frame.mirror_key,
                        frame.ring_cycle_ns, 9e9, -999.0, 99999.0, 1e5, 1e6, -1e6,
                        shutter_open=False, is_padding=True, sentinel_flag=(idx % 4 == 0),
                        optics_version=frame.optics_version,
                    )
                )
        return tuple(padded)
