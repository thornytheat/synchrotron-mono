> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Synchrotron Monochromator Thermal Drift Alignment Engine (`synchrotron_mono`)

`synchrotron_mono` is a standalone Python 3.11 standard-library engine for double-crystal monochromator (DCM) Bragg angle thermal-drift calibration on synchrotron beamlines. It performs causal telemetry slicing, shift-anchored moment normalization, error-free compensated mirror shard reduction, microbatch piezo-actuator gradient accumulation, outlier mirror quarantine, and SQLite WAL revision persistence with deterministic parity across arbitrary execution schedules.

## Quickstart

Run the full test suite and CLI diagnostics directly with Python 3.11 (no third-party dependencies):

```bash
# Run unit tests with unittest
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# Or run with pytest
pytest -q

# End-to-end sample beamline calibration demo
PYTHONPATH=src python3 -m synchrotron_mono.cli demo

# Throughput, p95 latency, and tracemalloc linear-memory probe
PYTHONPATH=src python3 -m synchrotron_mono.cli bench --items 1600 --batches 16

# Cross-schedule invariance, two-mirror field-protection, rollback/retraction, concurrency, and history-bound drills
PYTHONPATH=src python3 -m synchrotron_mono.cli fault-replay
# `fuzz` is an alias for fault-replay; `run` is an alias for `demo`.
PYTHONPATH=src python3 -m synchrotron_mono.cli fuzz

# Start local HTTP API server
PYTHONPATH=src python3 -m synchrotron_mono.cli serve --host 127.0.0.1 --port 8080
```

## Architecture & Modules

The codebase is organized as a strict directed acyclic graph of seven domain subpackages under `src/synchrotron_mono/`, orchestrated by `pipeline.py`, `http_api.py`, and `cli.py`:

| Subpackage | Responsibility |
| --- | --- |
| `beamline_packets` | Causal injection-cycle window cutoff, shutter-closed/padding/sentinel mask exclusion, deduplication, and canonical `(mirror_key, ring_cycle_ns, frame_id)` ordering. |
| `bragg_angle_norm` | Shift-anchored centered moments for Bragg pitch micro-radians, LN2 cooling flow, and white-beam heat load with zero-variance, empty-beam, and extreme flux-spike guards. |
| `mirror_shard_fold` | Error-free compensated `(hi, lo)` pair arithmetic with compressed residual expansion and sorted mirror-key folding for exact parity and drift-free retraction cancellation. |
| `photon_drift_fence` | Robust median/MAD outlier mirror attenuation and ring-dump quarantine gate, max-shifted log-domain flux weight normalization, stale optics-version rejection; two-mirror physical-channel detection (ring-current/flux collapse, LN2 cutoff, heat surge) with per-beamline field profiles and `mirror_local`/`beamline_local`/`ring_shared` protection-scope arbitration. |
| `piezo_grad_sched` | Microbatch piezo-drift gradient accumulation, L2 norm clipping, inverse-decay injection-cycle learning rate schedule, and strict optics-version epoch fencing. |
| `optics_wal_ledger` | Thread-safe SQLite WAL persistence (`optics_revisions`, `mirror_commits`, `drift_quarantine`) using `BEGIN IMMEDIATE` optimistic locking, idempotent batch keys, retraction recomputation, and rollback fencing. |
| `beam_parity_suite` | Six-schedule invariance probe (`full`, `single`, `micro`, `shuffled`, `multi_mirror`, `padded`) plus `tracemalloc` O(N) linear-memory scaling verification. |

## HTTP API Reference

When running `serve`, the `ThreadingHTTPServer` exposes JSON endpoints:

- `GET /healthz`: Service health and SQLite WAL journal mode.
- `GET /routes`: Registered endpoint catalog.
- `POST /api/v1/beamline/commit`: Commit an idempotent crystal telemetry calibration batch (`beamline_id`, `batch_key`, `cutoff_cycle_ns`, `expected_optics_version`, `frames`, optional `microbatch_size`, `strict_version`, `field_profile`). Responses include `quarantined_mirrors`, `protection_scope`, `field_protection` (scope + alarms), and `canonical_digest`; replaying a retracted batch key returns `409`.
- `GET /api/v1/beamline/revisions?beamline_id=<ID>`: Inspect revision history, committed batches, quarantined mirrors, and active piezo accumulator state.
- `GET /api/v1/beamline/field-scope?beamline_id=<ID>`: Inspect the bounded learned field-condition profile and capped ring-scope event log.
- `POST /api/v1/beamline/rollback`: Roll back a beamline to `target_version`, invalidating newer commits and advancing the monotonic fencing epoch.
- `POST /api/v1/beamline/retract`: Retract a late or corrupt `batch_key` and recompute compensated offsets from surviving commits via scheduler replay.

## Phase 2 Roadmap

Natural extension points planned for subsequent iterations:

1. **Multi-harmonic Bragg thermal model**: Extend `piezo_grad_sched` from two-axis `(pitch, roll)` piezo actuators to coupled crystal-bender curvature and secondary-crystal yaw axes.
2. **Continuous EPICS / Tango telemetry bridge**: Add a framed binary/CSV streaming ingest adapter feeding `beamline_packets` over local sockets without changing core reduction invariants.
3. **Adaptive cryo-loop feed-forward**: Couple `bragg_angle_norm` LN2 flow and heat-load covariance into predictive pre-compensation before storage-ring top-up injections.

## Optional Docker Deployment

To run the HTTP service in a container mapped to host port `18428`:

```bash
docker compose up -d --build
curl http://127.0.0.1:18428/healthz
docker compose down
```
