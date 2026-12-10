"""Contracts for the SQLite WAL monochromator optics ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class OptimisticConcurrencyError(RuntimeError):
    """Raised when expected optics_version conflicts with the current WAL head."""


class IdempotencyConflictError(RuntimeError):
    """Raised when an existing batch_key is resubmitted with a different digest."""


class LedgerNotFoundError(KeyError):
    """Raised when a requested revision or commit batch_key does not exist."""


@dataclass(frozen=True, slots=True)
class OpticsRevisionRecord:
    revision_id: int
    beamline_id: str
    optics_version: int
    parent_version: int
    step_index: int
    pitch_offset_urad: float
    roll_offset_urad: float
    canonical_digest: str
    status: str
    created_at_ns: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MirrorCommitRecord:
    batch_key: str
    beamline_id: str
    optics_version: int
    mirror_count: int
    active_frames: int
    pitch_grad_sum: float
    roll_grad_sum: float
    weight_sum: float
    delta_pitch_urad: float
    delta_roll_urad: float
    canonical_digest: str
    retracted: bool
    created_at_ns: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class QuarantineEntry:
    entry_id: int
    beamline_id: str
    optics_version: int
    mirror_key: str
    reason: str
    mad_zscore: float
    recorded_at_ns: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CommitRecordInput:
    beamline_id: str
    batch_key: str
    expected_optics_version: int
    step_index: int
    mirror_count: int
    active_frames: int
    pitch_grad_sum: float
    roll_grad_sum: float
    weight_sum: float
    delta_pitch_urad: float
    delta_roll_urad: float
    new_pitch_offset_urad: float
    new_roll_offset_urad: float
    canonical_digest: str
    quarantined_mirrors: tuple[tuple[str, str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class CommitOutcome:
    idempotent_replay: bool
    revision: OpticsRevisionRecord
    commit_record: MirrorCommitRecord


@dataclass(frozen=True, slots=True)
class RetractionOutcome:
    beamline_id: str
    retracted_batch_key: str
    previous_version: int
    new_optics_version: int
    recomputed_pitch_urad: float
    recomputed_roll_urad: float
    active_commit_count: int


@dataclass(frozen=True, slots=True)
class RollbackOutcome:
    beamline_id: str
    from_version: int
    restored_target_version: int
    new_optics_version: int
    invalidated_commits: int
    restored_pitch_urad: float
    restored_roll_urad: float
    restored_step_index: int
