"""Ring-dump quarantine arbiter, extreme flux scaling, and version fencing."""

from __future__ import annotations

import math
import statistics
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


class PhotonDriftFenceService:
    """Fences stale optics revisions and attenuates or quarantines glitch mirrors."""

    def __init__(self, config: DriftFenceConfig | None = None) -> None:
        self._config = config or DriftFenceConfig()

    @property
    def config(self) -> DriftFenceConfig:
        return self._config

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

    def evaluate_mirrors(
        self,
        beamline_id: str,
        frames: Sequence[CrystalTelemetryFrame],
        *,
        expected_optics_version: int = 0,
        strict_version: bool | None = None,
    ) -> DriftFenceDecision:
        """Assess mirror health, quarantine ring-dump glitches, and normalize weights."""
        valid_frames, stale_count = self.filter_stale_frames(
            frames,
            expected_optics_version,
            strict=strict_version,
        )
        if not valid_frames:
            return DriftFenceDecision(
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

        grouped: dict[str, list[CrystalTelemetryFrame]] = {}
        for frame in valid_frames:
            grouped.setdefault(frame.mirror_key, []).append(frame)

        mirror_keys = sorted(grouped)
        mirror_flux: dict[str, float] = {}
        mirror_grad_mag: dict[str, float] = {}

        for key in mirror_keys:
            bucket = grouped[key]
            flux_pair = CompensatedPair()
            pitch_pair = CompensatedPair()
            roll_pair = CompensatedPair()
            for item in bucket:
                flux_pair = fold_pair_value(flux_pair, item.photon_flux_log)
                pitch_pair = fold_pair_value(pitch_pair, item.grad_pitch)
                roll_pair = fold_pair_value(roll_pair, item.grad_roll)
            count = float(len(bucket))
            mirror_flux[key] = flux_pair.total / count
            mean_pitch = pitch_pair.total / count
            mean_roll = roll_pair.total / count
            mirror_grad_mag[key] = math.hypot(mean_pitch, mean_roll)

        raw_weights, flux_anchor = normalize_extreme_log_weights(
            mirror_flux,
            temperature=self._config.flux_temperature,
        )

        # Robust population spread across mirrors catches single-shard ring dumps or spikes.
        mag_values = [mirror_grad_mag[k] for k in mirror_keys]
        flux_values = [mirror_flux[k] for k in mirror_keys]
        med_mag, scale_mag = _robust_mad_scale(mag_values, self._config.mad_floor)
        med_flux = float(statistics.median(flux_values))

        pre_final: dict[str, float] = {}
        provisional: list[tuple[str, float, float, bool, str]] = []
        quarantined_keys: list[str] = []
        attenuated_keys: list[str] = []

        for key in mirror_keys:
            mag = mirror_grad_mag[key]
            flux = mirror_flux[key]
            mad_z = abs(mag - med_mag) / scale_mag if len(mirror_keys) >= 3 else 0.0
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

            if quarantined:
                quarantined_keys.append(key)
            elif attenuation < 1.0:
                attenuated_keys.append(key)

            weighted = raw_weights[key] * attenuation
            pre_final[key] = weighted
            provisional.append((key, mad_z, attenuation, quarantined, reason))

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
        for key, mad_z, attenuation, quarantined, reason in provisional:
            assessments.append(
                MirrorHealthAssessment(
                    mirror_key=key,
                    frame_count=len(grouped[key]),
                    mean_flux_log=mirror_flux[key],
                    grad_magnitude=mirror_grad_mag[key],
                    mad_zscore=mad_z,
                    attenuation_factor=attenuation,
                    raw_flux_weight=raw_weights[key],
                    final_weight=final_weights.get(key, 0.0),
                    quarantined=quarantined,
                    reason=reason,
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
            attenuated_mirrors=tuple(attenuated_keys),
            assessments=tuple(assessments),
            rejected_stale_count=stale_count,
            accepted_frame_ids=accepted_ids,
            flux_shift_anchor=flux_anchor,
        )
