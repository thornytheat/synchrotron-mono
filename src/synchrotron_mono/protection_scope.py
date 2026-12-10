"""Compatibility facade for field-condition protection-scope arbitration.

The implementation lives in
:mod:`synchrotron_mono.photon_drift_fence.field_conditions` (part of the
documented seven-package DAG).  This module re-exports the public surface so
callers can import the protection-scope layer by its domain name.
"""

from __future__ import annotations

from synchrotron_mono.photon_drift_fence.field_conditions import (
    ChannelBaseline,
    FieldAlarm,
    FieldAnomaly,
    FieldConditionProfile,
    FieldConditionRegistry,
    ProtectionScope,
    ProtectionScopeArbiter,
    ProtectionScopeDecision,
)

__all__ = [
    "ChannelBaseline",
    "FieldAlarm",
    "FieldAnomaly",
    "FieldConditionProfile",
    "FieldConditionRegistry",
    "ProtectionScope",
    "ProtectionScopeArbiter",
    "ProtectionScopeDecision",
]
