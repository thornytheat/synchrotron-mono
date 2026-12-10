# Engineering Design — `synchrotron_mono`

## 1. Problem Context

Double-crystal monochromators (DCM) on third- and fourth-generation synchrotron beamlines absorb hundreds of watts of white-beam heat load while holding Bragg pitch stability to sub-micro-radian precision. Telemetry arrives across multiple optical elements (`DCM-A`, `DCM-B`, `VFM-A`, `HFM-B`) with:

- Large static angular offsets (e.g., `142500.0` micro-radians plus sub-micro-radian drift).
- Interleaved shutter-closed slots, padding markers, and delayed or out-of-order network frames across injection cycles.
- Transient ring dumps or crystal encoder glitches affecting individual mirrors.
- Variable microbatch grouping across calibration workers.

Naive floating-point aggregation produces divergent piezo compensation updates depending on batch size, arrival order, shard partition, or padding cadence. `synchrotron_mono` eliminates schedule-induced numerical drift while preserving linear memory growth and atomic state recovery.

## 2. Subpackage Dependency Graph

The seven domain subpackages form an acyclic dependency hierarchy:

```
beamline_packets
   ├──> bragg_angle_norm
   └──> mirror_shard_fold
           ├──> photon_drift_fence
           ├──> piezo_grad_sched
           └──> optics_wal_ledger
                   └──> beam_parity_suite (integrates layers 1..5 for verification)
```

Cross-subpackage imports are restricted strictly to public package facades (`__init__.py`, `contracts.py`, `service.py`). No shared utility dump module exists.

## 3. Core Numerical & Consistency Mechanisms

### 3.1 Causal Slicing and Mask Isolation (`beamline_packets`)
- Frames with `ring_cycle_ns > cutoff_cycle_ns` are excluded before moment estimation or gradient folding so future injection cycles never leak backward into the current calibration window.
- Frames with `shutter_open=False`, `is_padding=True`, `sentinel_flag=True`, or non-finite numeric fields are removed cleanly with zero contribution.
- Surviving frames are canonically ordered by `(mirror_key, ring_cycle_ns, frame_id)` and deduplicated by `frame_id`.

### 3.2 Shift-Anchored Centered Moments (`bragg_angle_norm`)
- Before computing means or second moments on Bragg pitch, LN2 flow, or heat load, each sample is shifted relative to a deterministic lower anchor (`val - anchor`).
- Subtracting the large baseline removes catastrophic cancellation even when offsets exceed `1e9` with `1e-4` fluctuations.
- Independent partition states combine via exact anchor rebasing so parallel merges match full-window estimates.
- Channels with variance below `variance_eps` yield `0.0` z-scores; empty slices return a structured `empty_beam=True` report.

### 3.3 Error-Free Compensated Pair Reduction (`mirror_shard_fold`)
- Scalar additions split into exact `(hi, lo)` sum/error pairs and maintain a compressed non-overlapping residual tail.
- Mirror buckets are reduced in sorted `mirror_key` order and merged associatively/commutatively, yielding bit-identical weighted means and SHA-256 canonical digests across `full`, `single`, `micro`, `shuffled`, `multi_mirror`, and `padded` schedules.
- Retracting a previously folded batch negates its compensated pairs and folds them back, canceling to exact `0.0` without residual floating-point drift.

### 3.4 Drift Fencing and Extreme Flux Scaling (`photon_drift_fence`)
- Mirror log-flux scores are normalized after subtracting `max_score` in the log domain, avoiding exponential overflow on extreme positive spikes (`+900`) and `0/0` underflow on extreme negative scores (`-900`).
- Robust median and MAD dispersion across mirrors attenuates mild drift outliers and quarantines severe glitch or ring-dump mirrors before renormalizing surviving weights.
- Frames carrying `optics_version < expected_optics_version` are filtered or rejected in strict mode.
- **Two-mirror field protection (hardening):** the MAD z-score is degenerate with only two mirrors (`z ≡ 0.6745`), so quarantine is no longer gated on `len(mirror_keys) >= 3`. Per-mirror compensated means/extrema are computed for `photon_flux_log` (ring/beam-current proxy), optional `ring_current_ma`, `ln2_flow_lpm`, and `heat_load_w`. Deterministic rules detect ring-current/flux collapse, LN2 cutoff, and heat-load surge via conservative physical guards plus peer/profile-relative ratios; a two-mirror gradient-ratio guard catches pure encoder glitches.
- **Field-condition scope arbitration (`field_conditions.py`):** `FieldConditionRegistry` keeps constant-memory per-beamline Welford baselines (only accepted mirrors update them) and a capped ring-event deque. `ProtectionScopeArbiter` classifies each channel signature as `mirror_local` (exactly the abnormal mirror(s) are quarantined; survivor weights renormalize to the clean reference, bit-identical offsets/digests), `beamline_local` (all online mirrors share the signature), or `ring_shared` (same channel corroborated on another beamline within `ring_correlation_cycles_ns`), so fixed sensitive thresholds do not cross-beamline false-alarm under different site envelopes. Per-alarm scopes and the window verdict are returned in `DriftFenceDecision` and the commit response.

### 3.5 Fenced Microbatch Gradient Scheduling (`piezo_grad_sched`)
- Microbatch gradient sums accumulate into `PiezoAccumulatorState` via compensated pairs; L2 norm clipping and inverse-decay step scaling execute once per macro-step so splitting a batch into microbatches never alters clipping thresholds or final piezo offsets.
- Every accumulation and step verifies `incoming_optics_version == state.optics_version`.

### 3.6 SQLite WAL Concurrency and Epoch Fencing (`optics_wal_ledger`)
- File-backed databases enable `PRAGMA journal_mode=WAL` and `PRAGMA busy_timeout=5000`.
- Commits run inside explicit `BEGIN IMMEDIATE` transactions validating `expected_optics_version` against the current WAL head (`OptimisticConcurrencyError` on conflict) and enforcing unique `batch_key` idempotency (`IdempotencyConflictError` on digest mismatch).
- Both `retract_commit` and `rollback_to_version` mint a strictly higher monotonic `optics_version` epoch and reset downstream `PiezoAccumulatorState`, preventing any stale in-flight worker from committing pre-rollback gradients.
- The commit hot path probes `batch_key` via the primary key (`batch_key_exists`/`get_commit`) instead of loading the beamline's full commit history; latency and retained state of a scan are bounded by the scan window plus `O(beamlines)` accumulators.
- Replaying a `batch_key` whose row is `retracted=1` (a retraction or rollback invalidation) is rejected with `OptimisticConcurrencyError`, so a late duplicate of an old-epoch result cannot be re-served after a rollback.

### 3.7 Recompute Parity, Race Fencing, and History Bounds (`pipeline`)
- `PiezoGradientScheduler.replay_commit_records` replays persisted per-commit compensated scalar aggregates in `(optics_version, batch_key)` order through the same accumulation + single macro-step schedule used by live microbatches. `retract_batch` passes this replay as the ledger's recompute callback, so the fence revision stores a from-scratch survivor trajectory; `MonochromatorPipeline.recompute_beamline` verifies it against the WAL head within `1e-12`. Sharded, whole-batch, middle-retraction, and post-rollback recomputation therefore agree (drill residual `0.0` on the synthetic 48-frame sequence).
- All pipeline operations share one `RLock`; the ledger adds its own lock and `BEGIN IMMEDIATE` head check, giving linearizable rollback/late-commit interleavings. The `fault-replay`/`fuzz` CLI runs a threaded drill (6 late workers × 0.2 s against repeated rollbacks) asserting zero unexpected errors, no active late commits after the race, and a final stale write blocked.
- New field profiles and event logs are fixed-size summaries/capped deques; `run_history_scaling_probe` seeds 0/16/64 (CLI) or 0/32/128 (drill) historical commits and checks fixed-scan latency ratios stay flat; the parity bench keeps `linear_memory_ok` at 20k frames.

## 4. Phase 2 Extension Notes

- **Multi-beamline coordinated top-up windows**: Synchronize `cutoff_cycle_ns` across coupled insertion-device beamlines sharing one storage-ring booster clock.
- **Persistent checkpoint compaction**: Periodically snapshot retracted history in `optics_wal_ledger` into compressed archive tables for year-long synchrotron runs.
