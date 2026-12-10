"""Exact error-free compensated pair reduction and mirror-key shard folding."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

from synchrotron_mono.beamline_packets.contracts import CrystalTelemetryFrame
from synchrotron_mono.mirror_shard_fold.contracts import (
    CompensatedPair,
    FoldedBeamlineResult,
    MirrorReductionBucket,
    WeightedGradientItem,
)


def error_free_sum(a: float, b: float) -> tuple[float, float]:
    """Split float addition a + b into exact primary sum and rounding error."""
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _extract_terms(pair: CompensatedPair) -> list[float]:
    terms = [item for item in pair.residuals if item != 0.0]
    if pair.lo != 0.0:
        terms.append(pair.lo)
    if pair.hi != 0.0:
        terms.append(pair.hi)
    return terms


def _grow_exact_terms(existing: list[float], value: float) -> list[float]:
    if value == 0.0:
        return existing
    if not math.isfinite(value):
        raise ValueError("compensated reduction requires finite values")
    out: list[float] = []
    carry = float(value)
    for component in existing:
        hi, lo = error_free_sum(carry, component)
        if lo != 0.0:
            out.append(lo)
        carry = hi
    if carry != 0.0:
        out.append(carry)
    return out


def _compress_terms(terms: list[float]) -> CompensatedPair:
    if not terms:
        return CompensatedPair(0.0, 0.0, ())
    top_down: list[float] = []
    q = terms[-1]
    for idx in range(len(terms) - 2, -1, -1):
        hi, lo = error_free_sum(q, terms[idx])
        if lo != 0.0:
            top_down.append(hi)
            q = lo
        else:
            q = hi
    top_down.append(q)
    top_down.reverse()

    compressed: list[float] = []
    q = top_down[0]
    for idx in range(1, len(top_down)):
        hi, lo = error_free_sum(top_down[idx], q)
        if lo != 0.0:
            compressed.append(lo)
        q = hi
    if q != 0.0:
        compressed.append(q)

    if not compressed:
        return CompensatedPair(0.0, 0.0, ())
    if len(compressed) == 1:
        return CompensatedPair(compressed[0], 0.0, ())
    if len(compressed) == 2:
        return CompensatedPair(compressed[1], compressed[0], ())
    return CompensatedPair(compressed[-1], compressed[-2], tuple(compressed[:-2]))


def fold_pair_value(pair: CompensatedPair, value: float) -> CompensatedPair:
    """Accumulate one scalar into a compensated pair without rounding drift."""
    return _compress_terms(_grow_exact_terms(_extract_terms(pair), float(value)))


def merge_compensated_pairs(left: CompensatedPair, right: CompensatedPair) -> CompensatedPair:
    """Merge two compensated pairs associatively and commutatively."""
    terms = _extract_terms(left)
    for value in _extract_terms(right):
        terms = _grow_exact_terms(terms, value)
    return _compress_terms(terms)


def negate_compensated_pair(pair: CompensatedPair) -> CompensatedPair:
    """Return exact additive inverse of a compensated pair for retractions."""
    return CompensatedPair(
        -pair.hi if pair.hi != 0.0 else 0.0,
        -pair.lo if pair.lo != 0.0 else 0.0,
        tuple(-val for val in pair.residuals),
    )


def _compute_canonical_digest(
    beamline_id: str,
    buckets: Sequence[MirrorReductionBucket],
    pitch_total: CompensatedPair,
    roll_total: CompensatedPair,
    weight_total: CompensatedPair,
) -> str:
    payload = {
        "beamline_id": beamline_id,
        "pitch_total": f"{pitch_total.total:.15e}",
        "roll_total": f"{roll_total.total:.15e}",
        "weight_total": f"{weight_total.total:.15e}",
        "mirrors": [
            {
                "mirror_key": b.mirror_key, "active_count": b.active_count,
                "pitch": f"{b.pitch_pair.total:.15e}", "roll": f"{b.roll_pair.total:.15e}",
                "weight": f"{b.weight_pair.total:.15e}",
            }
            for b in sorted(buckets, key=lambda item: item.mirror_key)
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class MirrorShardReducer:
    """Order-invariant and partition-invariant reducer keyed by mirror shard."""

    def fold_items(self, beamline_id: str, items: Iterable[WeightedGradientItem]) -> FoldedBeamlineResult:
        grouped: dict[str, list[WeightedGradientItem]] = {}
        for item in items:
            if item.weight == 0.0:
                continue
            if item.weight < 0.0:
                raise ValueError("active item weights must be non-negative")
            grouped.setdefault(item.mirror_key, []).append(item)

        buckets: list[MirrorReductionBucket] = []
        for mirror_key in sorted(grouped):
            mirror_items = sorted(grouped[mirror_key], key=lambda entry: entry.frame_id)
            pitch_pair = roll_pair = weight_pair = CompensatedPair()
            for entry in mirror_items:
                pitch_pair = fold_pair_value(pitch_pair, entry.grad_pitch * entry.weight)
                roll_pair = fold_pair_value(roll_pair, entry.grad_roll * entry.weight)
                weight_pair = fold_pair_value(weight_pair, entry.weight)
            buckets.append(MirrorReductionBucket(mirror_key, len(mirror_items), 0, pitch_pair, roll_pair, weight_pair))
        return self.finalize_buckets(beamline_id, buckets)

    def fold_frames(
        self,
        beamline_id: str,
        frames: Sequence[CrystalTelemetryFrame],
        mirror_weights: Mapping[str, float] | None = None,
    ) -> FoldedBeamlineResult:
        items = [
            WeightedGradientItem(f.frame_id, f.mirror_key, f.grad_pitch, f.grad_roll, w)
            for f in frames
            if (w := (1.0 if mirror_weights is None else float(mirror_weights.get(f.mirror_key, 0.0)))) > 0.0
        ]
        return self.fold_items(beamline_id, items)

    def merge_results(self, beamline_id: str, partials: Iterable[FoldedBeamlineResult]) -> FoldedBeamlineResult:
        merged_map: dict[str, MirrorReductionBucket] = {}
        for part in partials:
            for bucket in part.mirror_buckets:
                existing = merged_map.get(bucket.mirror_key)
                if existing is None:
                    merged_map[bucket.mirror_key] = bucket
                else:
                    merged_map[bucket.mirror_key] = MirrorReductionBucket(
                        bucket.mirror_key,
                        existing.active_count + bucket.active_count,
                        existing.retracted_count + bucket.retracted_count,
                        merge_compensated_pairs(existing.pitch_pair, bucket.pitch_pair),
                        merge_compensated_pairs(existing.roll_pair, bucket.roll_pair),
                        merge_compensated_pairs(existing.weight_pair, bucket.weight_pair),
                    )
        return self.finalize_buckets(beamline_id, merged_map.values())

    def retract_result(self, base: FoldedBeamlineResult, retracted: FoldedBeamlineResult) -> FoldedBeamlineResult:
        negated = [
            MirrorReductionBucket(
                b.mirror_key, -b.active_count, b.active_count,
                negate_compensated_pair(b.pitch_pair),
                negate_compensated_pair(b.roll_pair),
                negate_compensated_pair(b.weight_pair),
            )
            for b in retracted.mirror_buckets
        ]
        merged = self.merge_results(base.beamline_id, (base, self.finalize_buckets(base.beamline_id, negated)))
        remaining = [b for b in merged.mirror_buckets if b.active_count > 0 or b.weight_pair.total != 0.0]
        return self.finalize_buckets(base.beamline_id, remaining, extra_retracted=merged.total_retracted)

    def finalize_buckets(
        self,
        beamline_id: str,
        buckets: Iterable[MirrorReductionBucket],
        *,
        extra_retracted: int = 0,
    ) -> FoldedBeamlineResult:
        ordered = tuple(sorted(buckets, key=lambda b: b.mirror_key))
        pitch_total = roll_total = weight_total = CompensatedPair()
        total_active, total_retracted = 0, extra_retracted
        for b in ordered:
            pitch_total = merge_compensated_pairs(pitch_total, b.pitch_pair)
            roll_total = merge_compensated_pairs(roll_total, b.roll_pair)
            weight_total = merge_compensated_pairs(weight_total, b.weight_pair)
            total_active += b.active_count
            total_retracted += b.retracted_count

        w_sum = weight_total.total
        mean_p = 0.0 if w_sum == 0.0 else pitch_total.total / w_sum
        mean_r = 0.0 if w_sum == 0.0 else roll_total.total / w_sum
        digest = _compute_canonical_digest(beamline_id, ordered, pitch_total, roll_total, weight_total)
        return FoldedBeamlineResult(
            beamline_id, total_active, total_retracted, pitch_total, roll_total,
            weight_total, mean_p, mean_r, ordered, digest,
        )
