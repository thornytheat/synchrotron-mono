# Interface & Data Contract Specification — `synchrotron_mono`

## 1. Telemetry Frame Schema (`CrystalTelemetryFrame`)

| Field | Type | Constraints / Semantics |
| --- | --- | --- |
| `frame_id` | `str` | Non-empty unique frame identifier within a batch window |
| `beamline_id` | `str` | Beamline identifier (e.g. `BL07-DCM`, `BL14-ID`) |
| `mirror_key` | `str` | Canonical optical element key (e.g. `DCM-A`, `DCM-B`, `VFM-A`, `HFM-B`) |
| `ring_cycle_ns` | `int` | Injection-cycle timestamp in nanoseconds; frames `> cutoff_cycle_ns` are excluded |
| `bragg_urad` | `float` | Bragg pitch encoder reading in micro-radians (finite) |
| `ln2_flow_lpm` | `float` | Liquid nitrogen cryo-cooling flow in L/min (finite) |
| `heat_load_w` | `float` | Incident white-beam thermal load in Watts (finite) |
| `photon_flux_log` | `float` | Log-scale photon flux intensity score (finite; extreme spikes safe) |
| `grad_pitch` | `float` | Piezo pitch compensation gradient observation (finite) |
| `grad_roll` | `float` | Piezo roll compensation gradient observation (finite) |
| `shutter_open` | `bool` | Default `true`; `false` excludes frame with zero contribution |
| `is_padding` | `bool` | Default `false`; `true` excludes frame with zero contribution |
| `sentinel_flag` | `bool` | Default `false`; `true` excludes frame with zero contribution |
| `optics_version` | `int` | Calibration epoch associated with the telemetry producer |
| `ring_current_ma` | `float \| null` | Optional storage-ring beam current in mA; when present participates in ring-current drop detection alongside `photon_flux_log` |

## 2. HTTP Endpoints

### `GET /healthz`
Returns `200 OK`:
```json
{
  "db_path": ":memory:",
  "journal_mode": "memory",
  "service": "synchrotron_mono",
  "status": "ok"
}
```

### `GET /routes`
Returns `200 OK` with `service` and `routes` array enumerating method, path, and description.

### `POST /api/v1/beamline/commit`
Request JSON:
```json
{
  "beamline_id": "BL07-DCM",
  "batch_key": "bl07-cycle-1001",
  "cutoff_cycle_ns": 1700000100000,
  "expected_optics_version": 0,
  "microbatch_size": 4,
  "strict_version": false,
  "frames": [ ... ]
}
```
Responses:
- `201 Created`: New batch committed; returns `optics_version`, `head_optics_version`, `canonical_digest`, `revision`, `step_receipt`, `quarantined_mirrors`, `attenuated_mirrors`, `protection_scope`, `field_protection`, and `field_alarms`.
- `200 OK`: Idempotent replay (`idempotent_replay: true`) when `batch_key` and `canonical_digest` match an existing active commit. Replaying a `batch_key` whose commit was retracted or invalidated by a rollback returns `409 Conflict` (late old-epoch result is fenced).
- `400 Bad Request`: Missing fields or invalid numeric/frame payload (including a non-object `field_profile`).
- `409 Conflict`: Optimistic concurrency version mismatch, stale optics epoch, idempotency digest conflict, or replay of a retracted/invalidated batch key.

The optional request field `field_profile` is a per-beamline operating envelope
`{beamline_id, ring_id, baselines: [{channel, center, scale, count}]}` used for
adaptive thresholds when site baselines differ (e.g. BL07 LN2 ≈ 18.4 L/min /
315 W vs BL14 ≈ 21.1 L/min / 480 W). When omitted, the engine uses bounded
profiles learned from accepted windows plus conservative physical guards.

### `GET /api/v1/beamline/revisions?beamline_id=<ID>`
Returns `200 OK` with `current_optics_version`, `latest_revision`, `revisions`, `commits`, `quarantined`, and `accumulator_state`.

### `GET /api/v1/beamline/field-scope?beamline_id=<ID>`
Returns `200 OK` with the bounded learned `profile` (per-channel `center`/`scale`/`count`), `ring_id`, capped `recent_events`, `retained_state_count`, and `event_window_max`. State size is `O(beamlines × channels + event_window_max)`; frames are never retained.

### `POST /api/v1/beamline/rollback`
Request JSON:
```json
{
  "beamline_id": "BL07-DCM",
  "target_version": 1
}
```
Returns `200 OK` with `from_version`, `restored_target_version`, `new_optics_version`, `invalidated_commits`, `restored_pitch_urad`, `restored_roll_urad`, and refreshed `accumulator_state`.

### `POST /api/v1/beamline/retract`
Request JSON:
```json
{
  "beamline_id": "BL07-DCM",
  "batch_key": "bl07-cycle-1002"
}
```
Returns `200 OK` with `retracted_batch_key`, `previous_version`, `new_optics_version`, `recomputed_pitch_urad`, `recomputed_roll_urad`, and refreshed `accumulator_state`.

## 3. CLI Subcommands

| Command | Options | Output |
| --- | --- | --- |
| `demo` (alias `run`) | `--sample-dir`, `--db-path` | Structured JSON calibration summary over sample scans |
| `bench` | `--items`, `--batches`, `--history-batches` | JSON throughput, `p95_ms`, `peak_memory_kb`, `bytes_per_item`, `linear_memory_ok`, and optional `history_scaling` latency-vs-history probe |
| `fault-replay` (alias `fuzz`) | *(none)* | JSON 6-mode parity report plus retraction & rollback isolation, two-mirror field-protection, rollback/late-message concurrency, recompute-consistency, and history-bound verdicts |
| `serve` | `--host`, `--port`, `--db-path` | Runs `ThreadingHTTPServer` until interrupted |

## 4. SQLite WAL Tables

1. `optics_revisions`: Monotonic `(beamline_id, optics_version)` snapshots recording `parent_version`, `step_index`, `pitch_offset_urad`, `roll_offset_urad`, `canonical_digest`, `status`, and `created_at_ns`.
2. `mirror_commits`: Idempotent `batch_key` primary-key table storing folded sums, applied deltas, digest, and `retracted` flag.
3. `drift_quarantine`: Append-only audit trail of quarantined `mirror_key`, `reason`, and `mad_zscore` per `optics_version`.

## 5. Planned Schema Extensions (Phase 2)

- Add optional `crystal_temp_k` and `piezo_voltage_v` telemetry channels for closed-loop hysteresis diagnostics.
- Support pagination cursors (`since_version`, `limit`) on `GET /api/v1/beamline/revisions`.
