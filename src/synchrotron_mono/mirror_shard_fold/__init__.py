"""Error-free compensated pair folding and canonical mirror-key reduction."""

from synchrotron_mono.mirror_shard_fold.contracts import (
    CompensatedPair,
    FoldedBeamlineResult,
    MirrorReductionBucket,
    WeightedGradientItem,
)
from synchrotron_mono.mirror_shard_fold.service import (
    MirrorShardReducer,
    error_free_sum,
    fold_pair_value,
    merge_compensated_pairs,
    negate_compensated_pair,
)

__all__ = [
    "CompensatedPair",
    "FoldedBeamlineResult",
    "MirrorReductionBucket",
    "MirrorShardReducer",
    "WeightedGradientItem",
    "error_free_sum",
    "fold_pair_value",
    "merge_compensated_pairs",
    "negate_compensated_pair",
]
