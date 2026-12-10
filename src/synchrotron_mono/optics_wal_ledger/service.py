"""SQLite WAL persistence for optics revisions, idempotent commits, and rollbacks."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from typing import Any, Callable

from synchrotron_mono.mirror_shard_fold.contracts import CompensatedPair
from synchrotron_mono.mirror_shard_fold.service import fold_pair_value
from synchrotron_mono.optics_wal_ledger.contracts import (
    CommitOutcome,
    CommitRecordInput,
    IdempotencyConflictError,
    LedgerNotFoundError,
    MirrorCommitRecord,
    OptimisticConcurrencyError,
    OpticsRevisionRecord,
    QuarantineEntry,
    RetractionOutcome,
    RollbackOutcome,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS optics_revisions ("
    "revision_id INTEGER PRIMARY KEY AUTOINCREMENT, beamline_id TEXT NOT NULL, "
    "optics_version INTEGER NOT NULL, parent_version INTEGER NOT NULL, "
    "step_index INTEGER NOT NULL, pitch_offset_urad REAL NOT NULL, "
    "roll_offset_urad REAL NOT NULL, canonical_digest TEXT NOT NULL, "
    "status TEXT NOT NULL, created_at_ns INTEGER NOT NULL, UNIQUE(beamline_id, optics_version));"
    "CREATE TABLE IF NOT EXISTS mirror_commits ("
    "batch_key TEXT PRIMARY KEY, beamline_id TEXT NOT NULL, optics_version INTEGER NOT NULL, "
    "mirror_count INTEGER NOT NULL, active_frames INTEGER NOT NULL, "
    "pitch_grad_sum REAL NOT NULL, roll_grad_sum REAL NOT NULL, weight_sum REAL NOT NULL, "
    "delta_pitch_urad REAL NOT NULL, delta_roll_urad REAL NOT NULL, "
    "canonical_digest TEXT NOT NULL, retracted INTEGER NOT NULL DEFAULT 0, created_at_ns INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS drift_quarantine ("
    "entry_id INTEGER PRIMARY KEY AUTOINCREMENT, beamline_id TEXT NOT NULL, "
    "optics_version INTEGER NOT NULL, mirror_key TEXT NOT NULL, reason TEXT NOT NULL, "
    "mad_zscore REAL NOT NULL, recorded_at_ns INTEGER NOT NULL);"
    "CREATE INDEX IF NOT EXISTS idx_rev_bl ON optics_revisions(beamline_id, optics_version DESC);"
    "CREATE INDEX IF NOT EXISTS idx_com_bl ON mirror_commits(beamline_id, optics_version ASC);"
)
_INS_REV = (
    "INSERT INTO optics_revisions(beamline_id,optics_version,parent_version,step_index,"
    "pitch_offset_urad,roll_offset_urad,canonical_digest,status,created_at_ns) VALUES (?,?,?,?,?,?,?,?,?)"
)
_INS_COMMIT = (
    "INSERT INTO mirror_commits(batch_key,beamline_id,optics_version,mirror_count,active_frames,"
    "pitch_grad_sum,roll_grad_sum,weight_sum,delta_pitch_urad,delta_roll_urad,canonical_digest,"
    "retracted,created_at_ns) VALUES (?,?,?,?,?,?,?,?,?,?,?,0,?)"
)
_INS_QUAR = (
    "INSERT INTO drift_quarantine(beamline_id,optics_version,mirror_key,reason,mad_zscore,"
    "recorded_at_ns) VALUES (?,?,?,?,?,?)"
)


def _to_rev(r: sqlite3.Row) -> OpticsRevisionRecord:
    return OpticsRevisionRecord(
        int(r["revision_id"]), str(r["beamline_id"]), int(r["optics_version"]),
        int(r["parent_version"]), int(r["step_index"]), float(r["pitch_offset_urad"]),
        float(r["roll_offset_urad"]), str(r["canonical_digest"]), str(r["status"]), int(r["created_at_ns"]),
    )


def _to_commit(r: sqlite3.Row) -> MirrorCommitRecord:
    return MirrorCommitRecord(
        str(r["batch_key"]), str(r["beamline_id"]), int(r["optics_version"]),
        int(r["mirror_count"]), int(r["active_frames"]), float(r["pitch_grad_sum"]),
        float(r["roll_grad_sum"]), float(r["weight_sum"]), float(r["delta_pitch_urad"]),
        float(r["delta_roll_urad"]), str(r["canonical_digest"]), bool(r["retracted"]), int(r["created_at_ns"]),
    )


class OpticsWalLedger:
    """Thread-safe SQLite WAL ledger enforcing optimistic concurrency and rollback."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            if db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
                self._conn.execute("PRAGMA synchronous = NORMAL")
            self._conn.executescript(_SCHEMA_SQL)

    @property
    def db_path(self) -> str:
        return self._db_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]) if row else "unknown"

    def get_latest_revision(self, beamline_id: str) -> OpticsRevisionRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM optics_revisions WHERE beamline_id=? ORDER BY optics_version DESC LIMIT 1",
                (beamline_id,),
            ).fetchone()
            return _to_rev(row) if row is not None else None

    def list_revisions(self, beamline_id: str) -> tuple[OpticsRevisionRecord, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM optics_revisions WHERE beamline_id=? ORDER BY optics_version ASC",
                (beamline_id,),
            ).fetchall()
            return tuple(_to_rev(r) for r in rows)

    def list_commits(self, beamline_id: str) -> tuple[MirrorCommitRecord, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM mirror_commits WHERE beamline_id=? ORDER BY optics_version ASC, batch_key ASC",
                (beamline_id,),
            ).fetchall()
            return tuple(_to_commit(r) for r in rows)

    def batch_key_exists(self, batch_key: str) -> bool:
        """O(1) primary-key existence probe so the commit hot path never loads history."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM mirror_commits WHERE batch_key=? LIMIT 1",
                (batch_key,),
            ).fetchone()
            return row is not None

    def get_commit(self, batch_key: str) -> MirrorCommitRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM mirror_commits WHERE batch_key=? LIMIT 1",
                (batch_key,),
            ).fetchone()
            return _to_commit(row) if row is not None else None

    def list_quarantine(self, beamline_id: str) -> tuple[QuarantineEntry, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM drift_quarantine WHERE beamline_id=? ORDER BY entry_id ASC",
                (beamline_id,),
            ).fetchall()
            return tuple(
                QuarantineEntry(
                    int(r["entry_id"]), str(r["beamline_id"]), int(r["optics_version"]),
                    str(r["mirror_key"]), str(r["reason"]), float(r["mad_zscore"]), int(r["recorded_at_ns"]),
                )
                for r in rows
            )

    def _head_version_unlocked(self, beamline_id: str) -> int:
        row = self._conn.execute(
            "SELECT optics_version FROM optics_revisions WHERE beamline_id=? ORDER BY optics_version DESC LIMIT 1",
            (beamline_id,),
        ).fetchone()
        return 0 if row is None else int(row["optics_version"])

    def commit_batch(self, rec: CommitRecordInput) -> CommitOutcome:
        """Atomically persist one calibration commit with BEGIN IMMEDIATE fencing."""
        now_ns = time.time_ns()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM mirror_commits WHERE batch_key=?", (rec.batch_key,)
                ).fetchone()
                if existing is not None:
                    cobj = _to_commit(existing)
                    if cobj.beamline_id != rec.beamline_id or cobj.canonical_digest != rec.canonical_digest:
                        raise IdempotencyConflictError(f"batch_key {rec.batch_key} digest conflict")
                    rev_row = self._conn.execute(
                        "SELECT * FROM optics_revisions WHERE beamline_id=? AND optics_version=?",
                        (cobj.beamline_id, cobj.optics_version),
                    ).fetchone()
                    self._conn.execute("COMMIT")
                    return CommitOutcome(True, _to_rev(rev_row), cobj)

                cur_ver = self._head_version_unlocked(rec.beamline_id)
                if cur_ver != rec.expected_optics_version:
                    raise OptimisticConcurrencyError(
                        f"beamline {rec.beamline_id} expected v{rec.expected_optics_version}, head v{cur_ver}"
                    )
                next_ver = cur_ver + 1
                cur = self._conn.execute(
                    _INS_REV,
                    (rec.beamline_id, next_ver, cur_ver, rec.step_index, rec.new_pitch_offset_urad,
                     rec.new_roll_offset_urad, rec.canonical_digest, "active", now_ns),
                )
                self._conn.execute(
                    _INS_COMMIT,
                    (rec.batch_key, rec.beamline_id, next_ver, rec.mirror_count, rec.active_frames,
                     rec.pitch_grad_sum, rec.roll_grad_sum, rec.weight_sum, rec.delta_pitch_urad,
                     rec.delta_roll_urad, rec.canonical_digest, now_ns),
                )
                for mkey, reason, mad_z in rec.quarantined_mirrors:
                    self._conn.execute(_INS_QUAR, (rec.beamline_id, next_ver, mkey, reason, mad_z, now_ns))
                self._conn.execute("COMMIT")
                return CommitOutcome(
                    False,
                    OpticsRevisionRecord(
                        int(cur.lastrowid), rec.beamline_id, next_ver, cur_ver, rec.step_index,
                        rec.new_pitch_offset_urad, rec.new_roll_offset_urad, rec.canonical_digest, "active", now_ns,
                    ),
                    MirrorCommitRecord(
                        rec.batch_key, rec.beamline_id, next_ver, rec.mirror_count, rec.active_frames,
                        rec.pitch_grad_sum, rec.roll_grad_sum, rec.weight_sum, rec.delta_pitch_urad,
                        rec.delta_roll_urad, rec.canonical_digest, False, now_ns,
                    ),
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_commit(
        self,
        beamline_id: str,
        batch_key: str,
        *,
        recompute: Callable[[tuple[MirrorCommitRecord, ...]], tuple[float, float, int]] | None = None,
    ) -> RetractionOutcome:
        """Retract a late or corrupt commit and recompute exact compensated offsets.

        When ``recompute`` is supplied it replays the surviving commit aggregates
        through the caller's deterministic scheduler so the fence revision matches
        a from-scratch sharded/whole-batch recomputation.  Without it the ledger
        falls back to exact compensated summation of stored per-commit deltas.
        """
        now_ns = time.time_ns()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if not self._conn.execute(
                    "SELECT 1 FROM mirror_commits WHERE beamline_id=? AND batch_key=?",
                    (beamline_id, batch_key),
                ).fetchone():
                    raise LedgerNotFoundError(f"commit {batch_key} not found for {beamline_id}")
                prev_ver = self._head_version_unlocked(beamline_id)
                self._conn.execute("UPDATE mirror_commits SET retracted=1 WHERE batch_key=?", (batch_key,))
                active_rows = self._conn.execute(
                    "SELECT delta_pitch_urad, delta_roll_urad, batch_key, pitch_grad_sum, "
                    "roll_grad_sum, weight_sum, active_frames, optics_version, mirror_count, "
                    "canonical_digest, retracted, created_at_ns, beamline_id "
                    "FROM mirror_commits "
                    "WHERE beamline_id=? AND retracted=0 ORDER BY optics_version ASC, batch_key ASC",
                    (beamline_id,),
                ).fetchall()
                active_records = tuple(_to_commit(row) for row in active_rows)
                if recompute is not None:
                    p_value, r_value, step_index = recompute(active_records)
                else:
                    p_pair, r_pair = CompensatedPair(), CompensatedPair()
                    for row in active_rows:
                        p_pair = fold_pair_value(p_pair, float(row["delta_pitch_urad"]))
                        r_pair = fold_pair_value(r_pair, float(row["delta_roll_urad"]))
                    p_value, r_value, step_index = p_pair.total, r_pair.total, len(active_rows)
                new_ver = prev_ver + 1
                keys = ",".join(str(r["batch_key"]) for r in active_rows)
                digest = hashlib.sha256(f"retract:{beamline_id}:{batch_key}:{keys}".encode()).hexdigest()
                self._conn.execute(
                    _INS_REV,
                    (beamline_id, new_ver, prev_ver, step_index, p_value, r_value,
                     digest, "retracted_recompute", now_ns),
                )
                self._conn.execute("COMMIT")
                return RetractionOutcome(
                    beamline_id, batch_key, prev_ver, new_ver, p_value, r_value, len(active_rows)
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_version(self, beamline_id: str, target_version: int) -> RollbackOutcome:
        """Restore target_version offsets under a fresh monotonic fencing epoch."""
        now_ns = time.time_ns()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                from_ver = self._head_version_unlocked(beamline_id)
                if from_ver == 0:
                    raise LedgerNotFoundError(f"beamline {beamline_id} has no revisions")
                if target_version == 0:
                    r_pitch, r_roll, r_step = 0.0, 0.0, 0
                else:
                    row = self._conn.execute(
                        "SELECT * FROM optics_revisions WHERE beamline_id=? AND optics_version=?",
                        (beamline_id, target_version),
                    ).fetchone()
                    if row is None:
                        raise LedgerNotFoundError(f"version {target_version} not found for {beamline_id}")
                    r_pitch, r_roll, r_step = (
                        float(row["pitch_offset_urad"]), float(row["roll_offset_urad"]), int(row["step_index"])
                    )
                cur = self._conn.execute(
                    "UPDATE mirror_commits SET retracted=1 WHERE beamline_id=? AND optics_version>? AND retracted=0",
                    (beamline_id, target_version),
                )
                new_ver = from_ver + 1
                digest = hashlib.sha256(
                    f"rollback:{beamline_id}:{from_ver}->{target_version}:{new_ver}".encode()
                ).hexdigest()
                self._conn.execute(
                    _INS_REV,
                    (beamline_id, new_ver, target_version, r_step, r_pitch, r_roll,
                     digest, "rollback_fenced", now_ns),
                )
                self._conn.execute("COMMIT")
                return RollbackOutcome(
                    beamline_id, from_ver, target_version, new_ver, int(cur.rowcount), r_pitch, r_roll, r_step
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def snapshot_summary(self, beamline_id: str) -> dict[str, Any]:
        latest = self.get_latest_revision(beamline_id)
        revs = self.list_revisions(beamline_id)
        return {
            "beamline_id": beamline_id,
            "current_optics_version": 0 if latest is None else latest.optics_version,
            "latest_revision": None if latest is None else latest.to_dict(),
            "revision_count": len(revs),
            "revisions": [r.to_dict() for r in revs],
            "commits": [c.to_dict() for c in self.list_commits(beamline_id)],
            "quarantined": [q.to_dict() for q in self.list_quarantine(beamline_id)],
        }
