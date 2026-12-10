"""Outlier mirror attenuation, flux normalization, field-scope arbitration, and version fencing."""

from synchrotron_mono.photon_drift_fence.contracts import (
    DriftFenceConfig,
    DriftFenceDecision,
    MirrorHealthAssessment,
    StaleOpticsVersionError,
)
from synchrotron_mono.photon_drift_fence.field_conditions import (
    HEAT_CHANNEL,
    KIND_GRAD_GLITCH,
    KIND_HEAT_SURGE,
    KIND_LN2_CUTOFF,
    KIND_RING_CURRENT_DROP,
    KIND_RING_FLUX_COLLAPSE,
    LN2_CHANNEL,
    FLUX_CHANNEL,
    RING_CURRENT_CHANNEL,
    FieldAlarm,
    FieldAnomaly,
    FieldConditionProfile,
    FieldConditionRegistry,
    ProtectionScope,
    ProtectionScopeArbiter,
    ProtectionScopeDecision,
    ChannelBaseline,
)
from synchrotron_mono.photon_drift_fence.service import (
    PhotonDriftFenceService,
    normalize_extreme_log_weights,
)

# Descriptive aliases for the field-condition scope arbiter.
FieldConditionArbiter = ProtectionScopeArbiter
ScopeArbiter = ProtectionScopeArbiter

__all__ = [
    "ChannelBaseline",
    "DriftFenceConfig",
    "DriftFenceDecision",
    "FieldAlarm",
    "FieldAnomaly",
    "FieldConditionArbiter",
    "FieldConditionProfile",
    "FieldConditionRegistry",
    "FLUX_CHANNEL",
    "HEAT_CHANNEL",
    "KIND_GRAD_GLITCH",
    "KIND_HEAT_SURGE",
    "KIND_LN2_CUTOFF",
    "KIND_RING_CURRENT_DROP",
    "KIND_RING_FLUX_COLLAPSE",
    "LN2_CHANNEL",
    "MirrorHealthAssessment",
    "PhotonDriftFenceService",
    "ProtectionScope",
    "ProtectionScopeArbiter",
    "ProtectionScopeDecision",
    "RING_CURRENT_CHANNEL",
    "ScopeArbiter",
    "StaleOpticsVersionError",
    "normalize_extreme_log_weights",
]
