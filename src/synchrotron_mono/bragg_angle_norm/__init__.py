"""Shifted centered-moment normalization and flux-safe scaling for Bragg telemetry."""

from synchrotron_mono.bragg_angle_norm.contracts import (
    BraggNormConfig,
    BraggNormalizationReport,
    ChannelMomentState,
    NormalizedFrameMetrics,
)
from synchrotron_mono.bragg_angle_norm.service import (
    BraggMomentAligner,
    compute_channel_moment,
    merge_channel_moments,
    stable_flux_confidences,
)

__all__ = [
    "BraggMomentAligner",
    "BraggNormConfig",
    "BraggNormalizationReport",
    "ChannelMomentState",
    "NormalizedFrameMetrics",
    "compute_channel_moment",
    "merge_channel_moments",
    "stable_flux_confidences",
]
