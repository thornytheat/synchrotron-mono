"""Shift-invariant centered-moment engine and extreme flux-spike scaling."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from synchrotron_mono.beamline_packets.contracts import (
    CanonicalPacketSlice,
    CrystalTelemetryFrame,
)
from synchrotron_mono.bragg_angle_norm.contracts import (
    BraggNormConfig,
    BraggNormalizationReport,
    ChannelMomentState,
    NormalizedFrameMetrics,
)


def _empty_moment(channel_name: str) -> ChannelMomentState:
    return ChannelMomentState(channel_name, 0, 0.0, 0.0, 0.0, 0.0, 0.0)


def compute_channel_moment(channel_name: str, values: Sequence[float]) -> ChannelMomentState:
    """Compute shift-anchored centered moments without large-offset cancellation."""
    if not values:
        return _empty_moment(channel_name)
    ordered = sorted(float(val) for val in values)
    anchor = ordered[0]
    count = len(ordered)
    shifted = [val - anchor for val in ordered]
    shifted_mean = math.fsum(shifted) / float(count)
    m2_sum = math.fsum((dx - shifted_mean) * (dx - shifted_mean) for dx in shifted)
    return ChannelMomentState(channel_name, count, anchor, shifted_mean, max(0.0, m2_sum), ordered[0], ordered[-1])


def merge_channel_moments(left: ChannelMomentState, right: ChannelMomentState) -> ChannelMomentState:
    """Combine two independently accumulated shifted moment states accurately."""
    if left.channel_name != right.channel_name:
        raise ValueError(f"cannot merge mismatched channels: {left.channel_name} vs {right.channel_name}")
    if left.count == 0:
        return right
    if right.count == 0:
        return left

    total = left.count + right.count
    new_anchor = min(left.anchor_offset, right.anchor_offset)
    left_rebased = (left.anchor_offset - new_anchor) + left.shifted_mean
    right_rebased = (right.anchor_offset - new_anchor) + right.shifted_mean
    delta = (right.anchor_offset - left.anchor_offset) + (right.shifted_mean - left.shifted_mean)
    combined_mean = (left.count * left_rebased + right.count * right_rebased) / float(total)
    cross = (delta * delta) * ((float(left.count) * float(right.count)) / float(total))
    return ChannelMomentState(
        left.channel_name, total, new_anchor, combined_mean,
        max(0.0, left.m2_sum + right.m2_sum + cross),
        min(left.min_value, right.min_value), max(left.max_value, right.max_value),
    )


def stable_flux_confidences(
    log_flux_values: Sequence[float],
    *,
    temperature: float = 1.0,
    min_confidence: float = 1e-6,
) -> tuple[tuple[float, ...], float]:
    """Map extreme log-flux values to finite normalized confidences without overflow."""
    if not log_flux_values:
        return (), 0.0
    if temperature <= 0.0:
        raise ValueError("flux temperature must be positive")
    scaled = [float(val) / temperature for val in log_flux_values]
    max_anchor = max(scaled)
    unnorm = [0.0 if (s - max_anchor) < -700.0 else math.exp(s - max_anchor) for s in scaled]
    total = math.fsum(unnorm)
    if total <= 0.0 or not math.isfinite(total):
        u = 1.0 / float(len(log_flux_values))
        return tuple(u for _ in log_flux_values), max_anchor
    raw = [max(min_confidence, val / total) for val in unnorm]
    renorm = math.fsum(raw)
    return tuple(val / renorm for val in raw), max_anchor


class BraggMomentAligner:
    """Aligns Bragg pitch, cryo LN2 flow, and thermal heat-load across batches."""

    def __init__(self, config: BraggNormConfig | None = None) -> None:
        self._config = config or BraggNormConfig()

    @property
    def config(self) -> BraggNormConfig:
        return self._config

    def _standardize_value(self, raw_value: float, moment: ChannelMomentState) -> float:
        variance = moment.variance(ddof=self._config.ddof)
        if moment.count == 0 or variance <= self._config.variance_eps:
            return 0.0
        return ((raw_value - moment.anchor_offset) - moment.shifted_mean) / math.sqrt(variance)

    def align_frames(self, beamline_id: str, frames: Sequence[CrystalTelemetryFrame]) -> BraggNormalizationReport:
        """Compute shift-safe moments and flux-calibrated frame weights."""
        if not frames:
            return BraggNormalizationReport(
                beamline_id, 0, True,
                _empty_moment("bragg_urad"), _empty_moment("ln2_flow_lpm"), _empty_moment("heat_load_w"),
                ("bragg_urad", "ln2_flow_lpm", "heat_load_w"), (), 0.0,
            )

        bragg_m = compute_channel_moment("bragg_urad", [f.bragg_urad for f in frames])
        ln2_m = compute_channel_moment("ln2_flow_lpm", [f.ln2_flow_lpm for f in frames])
        heat_m = compute_channel_moment("heat_load_w", [f.heat_load_w for f in frames])
        zero_var = tuple(
            s.channel_name for s in (bragg_m, ln2_m, heat_m)
            if s.variance(ddof=self._config.ddof) <= self._config.variance_eps
        )
        confidences, flux_anchor = stable_flux_confidences(
            [f.photon_flux_log for f in frames],
            temperature=self._config.flux_temperature, min_confidence=self._config.min_confidence,
        )
        normalized: list[NormalizedFrameMetrics] = []
        for frame, conf in zip(frames, confidences):
            zb = self._standardize_value(frame.bragg_urad, bragg_m)
            zl = self._standardize_value(frame.ln2_flow_lpm, ln2_m)
            zh = self._standardize_value(frame.heat_load_w, heat_m)
            eff = conf / (1.0 + 0.05 * (abs(zh) + abs(zl)))
            normalized.append(NormalizedFrameMetrics(frame.frame_id, frame.mirror_key, zb, zl, zh, conf, eff))

        return BraggNormalizationReport(
            beamline_id, len(frames), False, bragg_m, ln2_m, heat_m,
            zero_var, tuple(normalized), flux_anchor,
        )

    def align_slice(self, packet_slice: CanonicalPacketSlice) -> BraggNormalizationReport:
        return self.align_frames(packet_slice.beamline_id, packet_slice.active_frames)

    def merge_channel_partitions(
        self,
        channel_name: str,
        partitions: Iterable[Sequence[float]],
    ) -> ChannelMomentState:
        acc = _empty_moment(channel_name)
        for chunk in partitions:
            if chunk:
                acc = merge_channel_moments(acc, compute_channel_moment(channel_name, chunk))
        return acc
