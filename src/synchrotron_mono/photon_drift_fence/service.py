"""Causal mirror health fencing, multi-channel field detection, and weights.

The service keeps the original schedule-invariant robust MAD/flux behaviour for
three-or-more-mirror windows and adds physical-channel protection for the
two-mirror DCM case (ring/beam-current collapse, LN2 flow cutoff, heat-load
surge).  Candidate excursions are adjudicated by
:class:`ProtectionScopeArbiter`, which decides whether to isolate a single
abnormal mirror or treat a signature as a beamline/ring-wide common cause.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Mapping, Sequence

from synchrotron_mono.beamline_packets.contracts import CrystalTelemetryFrame
from synchrotron_mono.mirror_shard_fold.contracts import CompensatedPair
from synchrotron_mono.mirror_shard_fold.service import fold_pair_value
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
    ProtectionScope,
    ProtectionScopeArbiter,
    ProtectionScopeDecision,
    FieldAnomaly,
    FieldConditionProfile,
    FieldConditionRegistry,
    FLUX_CHANNEL,
    RING_CURRENT_CHANNEL,
)


def normalize_extreme_log_weights(
    mirror_scores: Mapping[str, float],
    *,
    temperature: float = 1.0,
) -> tuple[dict[str, float], float]:
    """Normalize arbitrary-magnitude log scores into finite weights summing to 1."""
    if not mirror_scores:
        return {}, 0.0
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")

    keys = sorted(mirror_scores)
    scaled = {key: float(mirror_scores[key]) / temperature for key in keys}
    max_score = max(scaled.values())

    exps: dict[str, float] = {}
    exp_sum = CompensatedPair()
    for key in keys:
        shifted = scaled[key] - max_score
        val = 0.0 if shifted < -700.0 else math.exp(shifted)
        exps[key] = val
        exp_sum = fold_pair_value(exp_sum, val)

    denom = exp_sum.total
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(len(keys))
        return {key: uniform for key in keys}, max_score

    return {key: exps[key] / denom for key in keys}, max_score


def _robust_mad_scale(values: Sequence[float], mad_floor: float) -> tuple[float, float]:
    if not values:
        return 0.0, mad_floor
    med = float(statistics.median(values))
    deviations = [abs(val - med) for val in values]
    mad = float(statistics.median(deviations))
    # Consistency factor 1.4826 scales MAD to match normal dispersion.
    scale = max(mad_floor, 1.4826 * mad)
    return med, scale


@dataclass(frozen=True, slots=True)
class _MirrorChannelStats:
    mirror_key: str
    frame_count: int
    mean_flux_log: float
    min_flux_log: float
    mean_ln2: float
    min_ln2: float
    mean_heat: float
    max_heat: float
    mean_ring_current: float | None
    grad_magnitude: float


# Display-reason priority when one mirror trips several physical channels.
_REASON_PRIORITY = (
    (KIND_LN2_CUTOFF, "ln2_flow_cutoff_quarantined"),
    (KIND_HEAT_SURGE, "heat_load_surge_quarantined"),
    (KIND_RING_CURRENT_DROP, "ring_current_drop_quarantined"),
    (KIND_RING_FLUX_COLLAPSE, "ring_dump_flux_collapse"),
    (KIND_GRAD_GLITCH, "glitch_grad_outlier_quarantined"),
)


def _peer_reference(values: Mapping[str, float], mirror_key: str) -> float | None:
    """Robust reference from the OTHER mirrors (single peer for n=2)."""
    others = [float(value) for key, value in values.items() if key != mirror_key]
    if not others:
        return None
    if len(others) == 1:
        return others[0]
    return float(statistics.median(others))


class PhotonDriftFenceService:
    """Fences stale optics revisions and attenuates or quarantines glitch mirrors."""

    def __init__(
        self,
        config: DriftFenceConfig | None = None,
        *,
        registry: FieldConditionRegistry | None = None,
        arbiter: ProtectionScopeArbiter | None = None,
    ) -> None:
        self._config = config or DriftFenceConfig()
        self._registry = registry or FieldConditionRegistry(
            correlation_cycles_ns=self._config.ring_correlation_cycles_ns,
        )
        self._arbiter = arbiter or ProtectionScopeArbiter(
            self._registry,
            correlation_cycles_ns=self._config.ring_correlation_cycles_ns,
        )

    @property
    def config(self) -> DriftFenceConfig:
        return self._config

    @property
    def registry(self) -> FieldConditionRegistry:
        return self._registry

    @property
    def arbiter(self) -> ProtectionScopeArbiter:
        return self._arbiter

    def filter_stale_frames(
        self,
        frames: Sequence[CrystalTelemetryFrame],
        expected_optics_version: int,
        *,
        strict: bool | None = None,
    ) -> tuple[tuple[CrystalTelemetryFrame, ...], int]:
        """Reject frames carrying an older optics version than the active epoch."""
        enforce_strict = (
            self._config.strict_version_fence if strict is None else strict
        )
        valid: list[CrystalTelemetryFrame] = []
        stale_count = 0

        for frame in frames:
            if frame.optics_version < expected_optics_version:
                stale_count += 1
                if enforce_strict:
                    raise StaleOpticsVersionError(
                        f"frame {frame.frame_id} has stale optics_version="
                        f"{frame.optics_version} < expected={expected_optics_version}"
                    )
                continue
            valid.append(frame)

        return tuple(valid), stale_count

    def _collect_channel_stats(
        self,
        grouped: Mapping[str, Sequence[CrystalTelemetryFrame]],
    ) -> dict[str, _MirrorChannelStats]:
        stats: dict[str, _MirrorChannelStats] = {}
        for key in sorted(grouped):
            bucket = grouped[key]
            flux_pair = CompensatedPair()
            ln2_pair = CompensatedPair()
            heat_pair = CompensatedPair()
            pitch_pair = CompensatedPair()
            roll_pair = CompensatedPair()
            ring_pair = CompensatedPair()
            ring_count = 0
            ln2_min = math.inf
            heat_max = -math.inf
            flux_min = math.inf
            for item in bucket:
                flux_pair = fold_pair_value(flux_pair, item.photon_flux_log)
                ln2_pair = fold_pair_value(ln2_pair, item.ln2_flow_lpm)
                heat_pair = fold_pair_value(heat_pair, item.heat_load_w)
                pitch_pair = fold_pair_value(pitch_pair, item.grad_pitch)
                roll_pair = fold_pair_value(roll_pair, item.grad_roll)
                ln2_min = min(ln2_min, item.ln2_flow_lpm)
                heat_max = max(heat_max, item.heat_load_w)
                flux_min = min(flux_min, item.photon_flux_log)
                if item.ring_current_ma is not None:
                    ring_pair = fold_pair_value(ring_pair, item.ring_current_ma)
                    ring_count += 1
            count = float(len(bucket))
            mean_pitch = pitch_pair.total / count
            mean_roll = roll_pair.total / count
            stats[key] = _MirrorChannelStats(
                mirror_key=key,
                frame_count=len(bucket),
                mean_flux_log=flux_pair.total / count,
                min_flux_log=flux_min,
                mean_ln2=ln2_pair.total / count,
                min_ln2=ln2_min,
                mean_heat=heat_pair.total / count,
                max_heat=heat_max,
                mean_ring_current=(ring_pair.total / float(ring_count) if ring_count else None),
                grad_magnitude=math.hypot(mean_pitch, mean_roll),
            )
        return stats

    def _detect_field_anomalies(
        self,
        beamline_id: str,
        stats_by_key: Mapping[str, _MirrorChannelStats],
        mirror_keys: Sequence[str],
        profile: FieldConditionProfile | None,
        cycle_ns: int | None,
        ring_id: str,
    ) -> list[FieldAnomaly]:
        """Evaluate physical-channel rules that work even with two mirrors."""
        cfg = self._config
        if not cfg.field_detection_enabled:
            return []

        flux_means = {k: s.mean_flux_log for k, s in stats_by_key.items()}
        ln2_means = {k: s.mean_ln2 for k, s in stats_by_key.items()}
        heat_means = {k: s.mean_heat for k, s in stats_by_key.items()}
        ring_means = {
            k: s.mean_ring_current for k, s in stats_by_key.items()
            if s.mean_ring_current is not None
        }
        grad_mags = {k: s.grad_magnitude for k, s in stats_by_key.items()}
        anomalies: list[FieldAnomaly] = []

        for key in mirror_keys:
            stats = stats_by_key[key]

            # --- LN2 cryo flow cutoff -------------------------------------------------
            ln2_profile_ref = profile.center(LN2_CHANNEL) if profile is not None else 0.0
            ln2_peer_ref = _peer_reference(ln2_means, key)
            ln2_ref = ln2_profile_ref if ln2_profile_ref > 0.0 else (ln2_peer_ref or 0.0)
            ln2_observed = min(stats.mean_ln2, stats.min_ln2)
            ln2_rule = ""
            if ln2_observed <= cfg.ln2_cutoff_abs_lpm:
                ln2_rule = (
                    f"ln2_flow {ln2_observed:.3f} <= absolute cutoff "
                    f"{cfg.ln2_cutoff_abs_lpm:.3f} L/min (mean {stats.mean_ln2:.3f})"
                )
            elif (
                ln2_ref > cfg.ln2_cutoff_abs_lpm
                and stats.mean_ln2 <= cfg.ln2_collapse_ratio * ln2_ref
            ):
                ln2_rule = (
                    f"ln2_flow mean {stats.mean_ln2:.3f} <= {cfg.ln2_collapse_ratio:.2f}x "
                    f"field baseline {ln2_ref:.3f} L/min"
                )
            if ln2_rule:
                anomalies.append(FieldAnomaly(
                    beamline_id=beamline_id, mirror_key=key, channel=LN2_CHANNEL,
                    kind=KIND_LN2_CUTOFF, observed=ln2_observed, reference=ln2_ref,
                    ratio=(ln2_observed / ln2_ref if ln2_ref > 0 else 0.0),
                    rule=ln2_rule, ring_cycle_ns=cycle_ns, ring_id=ring_id,
                ))

            # --- White-beam heat load surge -------------------------------------------
            heat_profile_ref = profile.center(HEAT_CHANNEL) if profile is not None else 0.0
            heat_peer_ref = _peer_reference(heat_means, key)
            heat_ref = heat_profile_ref if heat_profile_ref > 0.0 else (heat_peer_ref or 0.0)
            heat_observed = max(stats.mean_heat, stats.max_heat)
            heat_rule = ""
            if heat_observed >= cfg.heat_surge_abs_w:
                heat_rule = (
                    f"heat_load {heat_observed:.1f} >= absolute surge guard "
                    f"{cfg.heat_surge_abs_w:.1f} W (mean {stats.mean_heat:.1f})"
                )
            elif heat_ref > 0.0 and stats.mean_heat >= cfg.heat_surge_ratio * heat_ref:
                heat_rule = (
                    f"heat_load mean {stats.mean_heat:.1f} >= {cfg.heat_surge_ratio:.2f}x "
                    f"field baseline {heat_ref:.1f} W"
                )
            if heat_rule:
                anomalies.append(FieldAnomaly(
                    beamline_id=beamline_id, mirror_key=key, channel=HEAT_CHANNEL,
                    kind=KIND_HEAT_SURGE, observed=heat_observed, reference=heat_ref,
                    ratio=(heat_observed / heat_ref if heat_ref > 0 else 0.0),
                    rule=heat_rule, ring_cycle_ns=cycle_ns, ring_id=ring_id,
                ))

            # --- Photon flux / ring beam-current collapse -----------------------------
            flux_peer_ref = _peer_reference(flux_means, key)
            flux_observed = min(stats.mean_flux_log, stats.min_flux_log)
            flux_rule = ""
            if flux_observed <= cfg.flux_collapse_abs_log:
                flux_rule = (
                    f"log-flux {flux_observed:.3f} <= collapse level "
                    f"{cfg.flux_collapse_abs_log:.3f} (mean {stats.mean_flux_log:.3f})"
                )
            elif len(mirror_keys) == 2 and flux_peer_ref is not None:
                drop = flux_peer_ref - stats.mean_flux_log
                if drop >= cfg.flux_drop_peer_delta_n2:
                    flux_rule = (
                        f"two-mirror log-flux drop {drop:.3f} vs peer "
                        f"{flux_peer_ref:.3f} >= {cfg.flux_drop_peer_delta_n2:.3f}"
                    )
            if flux_rule:
                anomalies.append(FieldAnomaly(
                    beamline_id=beamline_id, mirror_key=key, channel=FLUX_CHANNEL,
                    kind=KIND_RING_FLUX_COLLAPSE, observed=flux_observed,
                    reference=float(flux_peer_ref if flux_peer_ref is not None else stats.mean_flux_log),
                    ratio=(
                        math.exp(stats.mean_flux_log - flux_peer_ref)
                        if flux_peer_ref is not None else 1.0
                    ),
                    rule=flux_rule, ring_cycle_ns=cycle_ns, ring_id=ring_id,
                ))

            # --- Optional dedicated ring current channel ------------------------------
            if stats.mean_ring_current is not None:
                ring_profile_ref = (
                    profile.center(RING_CURRENT_CHANNEL) if profile is not None else 0.0
                )
                ring_peer_ref = _peer_reference(ring_means, key) if ring_means else None
                ring_ref = ring_profile_ref if ring_profile_ref > 0.0 else (ring_peer_ref or 0.0)
                if ring_ref > 0.0 and stats.mean_ring_current <= cfg.ring_current_drop_ratio * ring_ref:
                    anomalies.append(FieldAnomaly(
                        beamline_id=beamline_id, mirror_key=key,
                        channel=RING_CURRENT_CHANNEL, kind=KIND_RING_CURRENT_DROP,
                        observed=stats.mean_ring_current, reference=ring_ref,
                        ratio=stats.mean_ring_current / ring_ref,
                        rule=(
                            f"ring_current {stats.mean_ring_current:.3f} <= "
                            f"{cfg.ring_current_drop_ratio:.2f}x baseline {ring_ref:.3f} mA"
                        ),
                        ring_cycle_ns=cycle_ns, ring_id=ring_id,
                    ))

            # --- Two-mirror gradient glitch guard (MAD is degenerate at n=2) ----------
            if len(mirror_keys) == 2:
                grad_peer_ref = _peer_reference(grad_mags, key)
                if (
                    stats.grad_magnitude >= cfg.two_mirror_grad_abs_norm
                    and grad_peer_ref is not None
                    and (
                        grad_peer_ref <= 0.0
                        or stats.grad_magnitude >= cfg.two_mirror_grad_peer_ratio * grad_peer_ref
                    )
                ):
                    anomalies.append(FieldAnomaly(
                        beamline_id=beamline_id, mirror_key=key, channel="grad_magnitude",
                        kind=KIND_GRAD_GLITCH, observed=stats.grad_magnitude,
                        reference=float(grad_peer_ref),
                        ratio=(stats.grad_magnitude / grad_peer_ref if grad_peer_ref > 0 else math.inf),
                        rule=(
                            f"two-mirror gradient norm {stats.grad_magnitude:.3f} >= "
                            f"{cfg.two_mirror_grad_peer_ratio:.1f}x peer {grad_peer_ref:.3f} "
                            f"and abs guard {cfg.two_mirror_grad_abs_norm:.3f}"
                        ),
                        ring_cycle_ns=cycle_ns, ring_id=ring_id,
                    ))

        return anomalies

    @staticmethod
    def _primary_field_reason(anomalies: Sequence[FieldAnomaly]) -> str | None:
        by_kind = {item.kind: item for item in anomalies}
        for kind, reason in _REASON_PRIORITY:
            if kind in by_kind:
                return reason
        return None

    def evaluate_mirrors(
        self,
        beamline_id: str,
        frames: Sequence[CrystalTelemetryFrame],
        *,
        expected_optics_version: int = 0,
        strict_version: bool | None = None,
        field_profile: FieldConditionProfile | None = None,
    ) -> DriftFenceDecision:
        """Assess mirror health, quarantine ring-dump glitches, and normalize weights."""
        valid_frames, stale_count = self.filter_stale_frames(
            frames,
            expected_optics_version,
            strict=strict_version,
        )
        empty_kwargs: dict[str, object] = dict(
            beamline_id=beamline_id,
            expected_optics_version=expected_optics_version,
            accepted_weights={},
            quarantined_mirrors=(),
            attenuated_mirrors=(),
            assessments=(),
            rejected_stale_count=stale_count,
            accepted_frame_ids=(),
            flux_shift_anchor=0.0,
        )
        if not valid_frames:
            return DriftFenceDecision(**empty_kwargs)  # type: ignore[arg-type]

        grouped: dict[str, list[CrystalTelemetryFrame]] = {}
        for frame in valid_frames:
            grouped.setdefault(frame.mirror_key, []).append(frame)

        mirror_keys = sorted(grouped)
        stats_by_key = self._collect_channel_stats(grouped)
        mirror_flux = {key: stats_by_key[key].mean_flux_log for key in mirror_keys}
        mirror_grad_mag = {key: stats_by_key[key].grad_magnitude for key in mirror_keys}

        raw_weights, flux_anchor = normalize_extreme_log_weights(
            mirror_flux,
            temperature=self._config.flux_temperature,
        )

        # Robust population spread across mirrors catches single-shard ring dumps or spikes.
        mag_values = [mirror_grad_mag[k] for k in mirror_keys]
        flux_values = [mirror_flux[k] for k in mirror_keys]
        med_mag, scale_mag = _robust_mad_scale(mag_values, self._config.mad_floor)
        med_flux = float(statistics.median(flux_values))

        # Legacy MAD/median verdict (bit-stable behaviour for >=3 mirrors).
        legacy_attenuation: dict[str, float] = {}
        legacy_quarantined: set[str] = set()
        legacy_reason: dict[str, str] = {}
        mad_z_by_key: dict[str, float] = {}
        for key in mirror_keys:
            mag = mirror_grad_mag[key]
            flux = mirror_flux[key]
            mad_z = abs(mag - med_mag) / scale_mag if len(mirror_keys) >= 3 else 0.0
            mad_z_by_key[key] = mad_z
            flux_drop = med_flux - flux

            quarantined = False
            attenuation = 1.0
            reason = "healthy"

            if len(mirror_keys) >= 3 and flux_drop >= self._config.min_flux_drop_delta:
                quarantined = True
                attenuation = 0.0
                reason = "ring_dump_flux_collapse"
            elif len(mirror_keys) >= 3 and mad_z >= self._config.quarantine_mad_z:
                quarantined = True
                attenuation = 0.0
                reason = "glitch_grad_outlier_quarantined"
            elif len(mirror_keys) >= 3 and mad_z >= self._config.attenuation_mad_z:
                excess = mad_z - self._config.attenuation_mad_z
                attenuation = 1.0 / (1.0 + excess * excess)
                reason = "drift_outlier_attenuated"

            legacy_attenuation[key] = attenuation
            legacy_reason[key] = reason
            if quarantined:
                legacy_quarantined.add(key)

        # Multi-channel field detection + scope adjudication (works at n=2 and beyond).
        cycle_ns = max((int(f.ring_cycle_ns) for f in valid_frames), default=None)
        ring_id = (
            field_profile.ring_id if field_profile is not None
            else self._registry.ring_of(beamline_id)
        )
        profile = field_profile if field_profile is not None else self._registry.profile_for(beamline_id)
        anomalies = self._detect_field_anomalies(
            beamline_id, stats_by_key, mirror_keys, profile, cycle_ns, ring_id,
        )
        scope_decision: ProtectionScopeDecision = self._arbiter.adjudicate(
            beamline_id, anomalies, mirror_keys=mirror_keys,
            ring_cycle_ns=cycle_ns, ring_id=ring_id,
        )
        field_quarantine = set(scope_decision.quarantine_mirrors)
        field_by_key: dict[str, list[FieldAnomaly]] = {}
        for anomaly in anomalies:
            field_by_key.setdefault(anomaly.mirror_key, []).append(anomaly)
        quarantined_set = legacy_quarantined | field_quarantine
        quarantined_keys = sorted(quarantined_set)

        # Record bounded field-condition observations.  A channel's learned
        # baseline is shaped only by mirrors that are healthy on THAT channel
        # (and not quarantined), so a fault window cannot poison its own profile.
        anomalous_channels_by_key: dict[str, set[str]] = {}
        for anomaly in anomalies:
            if anomaly.severity == "critical":
                anomalous_channels_by_key.setdefault(anomaly.mirror_key, set()).add(anomaly.channel)
        self._registry.register_ring(beamline_id, ring_id)
        for channel, getter in (
            (LN2_CHANNEL, lambda k: stats_by_key[k].mean_ln2),
            (HEAT_CHANNEL, lambda k: stats_by_key[k].mean_heat),
            (FLUX_CHANNEL, lambda k: stats_by_key[k].mean_flux_log),
            (RING_CURRENT_CHANNEL, lambda k: stats_by_key[k].mean_ring_current),
        ):
            values = [
                getter(key)
                for key in mirror_keys
                if key not in quarantined_set
                and channel not in anomalous_channels_by_key.get(key, set())
                and getter(key) is not None
            ]
            if values:
                self._registry.observe_channel_values(
                    beamline_id, channel, values, ring_id=ring_id,
                )
        self._registry.observe_window_count(beamline_id)
        self._registry.record_anomalies(anomalies)

        # Merge attenuation: quarantine wins; otherwise legacy mild attenuation stands.
        final_attenuation: dict[str, float] = {}
        final_reason: dict[str, str] = {}
        for key in mirror_keys:
            if key in quarantined_set:
                final_attenuation[key] = 0.0
                if key in legacy_quarantined:
                    final_reason[key] = legacy_reason[key]
                else:
                    final_reason[key] = self._primary_field_reason(field_by_key.get(key, ())) or (
                        "field_condition_quarantined"
                    )
            else:
                final_attenuation[key] = legacy_attenuation[key]
                final_reason[key] = legacy_reason[key]

        attenuated_keys = tuple(
            key for key in mirror_keys
            if key not in quarantined_set and final_attenuation[key] < 1.0
        )

        pre_final: dict[str, float] = {}
        for key in mirror_keys:
            pre_final[key] = raw_weights[key] * final_attenuation[key]

        # Renormalize surviving mirrors cleanly so accepted weights sum to 1.0.
        surviving_sum = CompensatedPair()
        for key in mirror_keys:
            surviving_sum = fold_pair_value(surviving_sum, pre_final[key])

        final_weights: dict[str, float] = {}
        denom = surviving_sum.total
        if denom > 0.0:
            for key in mirror_keys:
                if pre_final[key] > 0.0:
                    final_weights[key] = pre_final[key] / denom

        assessments: list[MirrorHealthAssessment] = []
        for key in mirror_keys:
            key_anomalies = field_by_key.get(key, ())
            field_score = 0.0
            for anomaly in key_anomalies:
                if math.isfinite(anomaly.ratio):
                    field_score = max(field_score, abs(anomaly.ratio - 1.0))
            assessments.append(
                MirrorHealthAssessment(
                    mirror_key=key,
                    frame_count=stats_by_key[key].frame_count,
                    mean_flux_log=stats_by_key[key].mean_flux_log,
                    grad_magnitude=stats_by_key[key].grad_magnitude,
                    mad_zscore=mad_z_by_key[key],
                    attenuation_factor=final_attenuation[key],
                    raw_flux_weight=raw_weights[key],
                    final_weight=final_weights.get(key, 0.0),
                    quarantined=key in quarantined_set,
                    reason=final_reason[key],
                    anomaly_channels=tuple(sorted({a.channel for a in key_anomalies})),
                    field_zscore=field_score,
                )
            )

        accepted_ids = tuple(
            frame.frame_id
            for frame in valid_frames
            if frame.mirror_key in final_weights
        )

        return DriftFenceDecision(
            beamline_id=beamline_id,
            expected_optics_version=expected_optics_version,
            accepted_weights=final_weights,
            quarantined_mirrors=tuple(quarantined_keys),
            attenuated_mirrors=attenuated_keys,
            assessments=tuple(assessments),
            rejected_stale_count=stale_count,
            accepted_frame_ids=accepted_ids,
            flux_shift_anchor=flux_anchor,
            protection_scope=scope_decision.scope,
            field_alarms=scope_decision.alarms,
            scope_decision=scope_decision,
        )
