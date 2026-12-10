"""Field-condition baselines and protection-scope arbitration.

Fixed physical thresholds are fast and sensitive, but different beamlines run at
different nominal cryo flows and heat loads (e.g. BL07 ~18.4 L/min / ~315 W vs
BL14 ~21.2 L/min / ~480 W) and a storage-ring top-up or beam-current dump is a
shared common cause that must not be blamed on individual mirrors across
beamlines.  This module keeps *bounded* per-beamline channel summaries (no frame
retention, no history growth) and adjudicates whether an anomaly is:

* ``mirror_local``   - one mirror (or a clear minority) inside one beamline;
                       the abnormal mirror is quarantined and survivors stay put;
* ``beamline_local`` - every mirror of one beamline shares the signature
                       (e.g. a beamline cryo-loop failure);
* ``ring_shared``    - the same signature is corroborated on another beamline
                       sharing the storage-ring clock / beam current;
* ``unresolved``     - insufficient evidence for a protection action.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

# Canonical telemetry channels that carry field-condition evidence.
FLUX_CHANNEL = "photon_flux_log"
LN2_CHANNEL = "ln2_flow_lpm"
HEAT_CHANNEL = "heat_load_w"
RING_CURRENT_CHANNEL = "ring_current_ma"

# Stable anomaly kinds (also used as audit reason tokens).
KIND_RING_FLUX_COLLAPSE = "ring_dump_flux_collapse"
KIND_RING_CURRENT_DROP = "ring_current_drop"
KIND_LN2_CUTOFF = "ln2_flow_cutoff"
KIND_HEAT_SURGE = "heat_load_surge"
KIND_GRAD_GLITCH = "glitch_grad_outlier"

SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"


class ProtectionScope:
    """Adjudicated protection scope for one calibration window."""

    MIRROR_LOCAL = "mirror_local"
    BEAMLINE_LOCAL = "beamline_local"
    RING_SHARED = "ring_shared"
    UNRESOLVED = "unresolved"

    ALL = (MIRROR_LOCAL, BEAMLINE_LOCAL, RING_SHARED, UNRESOLVED)


@dataclass(frozen=True, slots=True)
class ChannelBaseline:
    """Bounded robust-ish summary of one physical channel on one beamline."""

    channel: str
    center: float
    scale: float
    count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel, "center": self.center,
            "scale": self.scale, "count": self.count,
        }


@dataclass(frozen=True, slots=True)
class FieldConditionProfile:
    """Per-beamline operating envelope learned from accepted windows."""

    beamline_id: str
    ring_id: str = "RING-DEFAULT"
    baselines: tuple[ChannelBaseline, ...] = ()
    observed_windows: int = 0

    def baseline(self, channel: str) -> ChannelBaseline | None:
        for item in self.baselines:
            if item.channel == channel:
                return item
        return None

    def center(self, channel: str, default: float = 0.0) -> float:
        item = self.baseline(channel)
        return default if item is None else item.center

    def to_dict(self) -> dict[str, Any]:
        return {
            "beamline_id": self.beamline_id, "ring_id": self.ring_id,
            "observed_windows": self.observed_windows,
            "baselines": [item.to_dict() for item in self.baselines],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> FieldConditionProfile:
        baselines = tuple(
            ChannelBaseline(
                channel=str(item["channel"]), center=float(item["center"]),
                scale=float(item.get("scale", 0.0)), count=int(item.get("count", 0)),
            )
            for item in payload.get("baselines", ())
        )
        return cls(
            beamline_id=str(payload["beamline_id"]),
            ring_id=str(payload.get("ring_id", "RING-DEFAULT")),
            baselines=baselines,
            observed_windows=int(payload.get("observed_windows", 0)),
        )


@dataclass(frozen=True, slots=True)
class FieldAnomaly:
    """One channel-level excursion observed on one mirror."""

    beamline_id: str
    mirror_key: str
    channel: str
    kind: str
    observed: float
    reference: float
    ratio: float
    severity: str = SEVERITY_CRITICAL
    rule: str = ""
    ring_cycle_ns: int | None = None
    ring_id: str = "RING-DEFAULT"

    def to_dict(self) -> dict[str, Any]:
        return {
            "beamline_id": self.beamline_id, "mirror_key": self.mirror_key,
            "channel": self.channel, "kind": self.kind,
            "observed": self.observed, "reference": self.reference,
            "ratio": self.ratio, "severity": self.severity, "rule": self.rule,
            "ring_cycle_ns": self.ring_cycle_ns, "ring_id": self.ring_id,
        }


@dataclass(frozen=True, slots=True)
class FieldAlarm:
    """User/API-facing protection alarm carrying its adjudicated scope."""

    scope: str
    beamline_id: str
    kind: str
    channel: str
    mirror_key: str | None
    observed: float
    reference: float
    ratio: float
    severity: str
    reason: str
    ring_cycle_ns: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope, "beamline_id": self.beamline_id, "kind": self.kind,
            "channel": self.channel, "mirror_key": self.mirror_key,
            "observed": self.observed, "reference": self.reference, "ratio": self.ratio,
            "severity": self.severity, "reason": self.reason,
            "ring_cycle_ns": self.ring_cycle_ns,
        }


@dataclass(frozen=True, slots=True)
class ProtectionScopeDecision:
    """Result of adjudicating one window's field anomalies."""

    beamline_id: str
    scope: str
    ring_id: str
    quarantine_mirrors: tuple[str, ...]
    alarms: tuple[FieldAlarm, ...]
    anomaly_channels: tuple[str, ...]
    reason: str
    cross_beamline_correlated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "beamline_id": self.beamline_id, "scope": self.scope, "ring_id": self.ring_id,
            "quarantine_mirrors": list(self.quarantine_mirrors),
            "alarms": [item.to_dict() for item in self.alarms],
            "anomaly_channels": list(self.anomaly_channels),
            "reason": self.reason,
            "cross_beamline_correlated": self.cross_beamline_correlated,
        }


class _ChannelAccumulator:
    """Constant-memory Welford summary for one beamline/channel."""

    __slots__ = ("count", "mean", "m2", "min_value", "max_value")

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_value = float("inf")
        self.max_value = float("-inf")

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / float(self.count)
        self.m2 += delta * (value - self.mean)
        if value < self.min_value:
            self.min_value = value
        if value > self.max_value:
            self.max_value = value

    def baseline(self, channel: str, scale_floor: float) -> ChannelBaseline:
        variance = self.m2 / float(self.count) if self.count else 0.0
        return ChannelBaseline(
            channel=channel, center=self.mean,
            scale=max(scale_floor, 1.4826 * (variance ** 0.5)), count=self.count,
        )


class FieldConditionRegistry:
    """Bounded per-beamline field profiles plus a capped ring-event log.

    State size is O(beamlines x channels + event_window_max); telemetry frames
    are never retained, so scan latency/memory cannot grow with history length.
    """

    def __init__(
        self,
        *,
        event_window_max: int = 256,
        correlation_cycles_ns: int = 2_000_000,
        scale_floor: float = 1e-6,
    ) -> None:
        self._event_window_max = int(event_window_max)
        self._correlation_cycles_ns = int(correlation_cycles_ns)
        self._scale_floor = float(scale_floor)
        self._profiles: dict[str, dict[str, _ChannelAccumulator]] = {}
        self._rings: dict[str, str] = {}
        # Capped audit/correlation log of critical anomalies.
        self.event_log: deque[FieldAnomaly] = deque(maxlen=self._event_window_max)
        self._windows: dict[str, int] = {}

    @property
    def correlation_cycles_ns(self) -> int:
        return self._correlation_cycles_ns

    def register_ring(self, beamline_id: str, ring_id: str) -> None:
        self._rings[beamline_id] = ring_id or "RING-DEFAULT"

    def ring_of(self, beamline_id: str) -> str:
        return self._rings.get(beamline_id, "RING-DEFAULT")

    def observe_channel_values(
        self,
        beamline_id: str,
        channel: str,
        values: Sequence[float],
        *,
        ring_id: str | None = None,
    ) -> None:
        """Fold accepted-mirror channel observations into the bounded profile."""
        if ring_id is not None:
            self.register_ring(beamline_id, ring_id)
        if not values:
            return
        channels = self._profiles.setdefault(beamline_id, {})
        acc = channels.get(channel)
        if acc is None:
            acc = _ChannelAccumulator()
            channels[channel] = acc
        for value in values:
            if value is not None:
                acc.update(float(value))

    def observe_window_count(self, beamline_id: str) -> None:
        self._windows[beamline_id] = self._windows.get(beamline_id, 0) + 1

    def profile_for(self, beamline_id: str) -> FieldConditionProfile:
        channels = self._profiles.get(beamline_id, {})
        baselines = tuple(
            acc.baseline(channel, self._scale_floor)
            for channel, acc in sorted(channels.items())
        )
        return FieldConditionProfile(
            beamline_id=beamline_id, ring_id=self.ring_of(beamline_id),
            baselines=baselines, observed_windows=self._windows.get(beamline_id, 0),
        )

    def record_anomalies(self, anomalies: Sequence[FieldAnomaly]) -> None:
        for anomaly in anomalies:
            if anomaly.severity == SEVERITY_CRITICAL:
                self.event_log.append(anomaly)

    def correlated_peer_events(
        self,
        anomaly: FieldAnomaly,
        *,
        max_age_cycles_ns: int | None = None,
    ) -> tuple[FieldAnomaly, ...]:
        """Return same-channel critical events from OTHER beamlines on the ring."""
        window = self._correlation_cycles_ns if max_age_cycles_ns is None else max_age_cycles_ns
        current_cycle = anomaly.ring_cycle_ns
        peers: list[FieldAnomaly] = []
        for prior in self.event_log:
            if prior.beamline_id == anomaly.beamline_id:
                continue
            if prior.ring_id != anomaly.ring_id:
                continue
            if prior.channel != anomaly.channel and prior.kind != anomaly.kind:
                continue
            if current_cycle is not None and prior.ring_cycle_ns is not None:
                if abs(int(prior.ring_cycle_ns) - int(current_cycle)) > window:
                    continue
            peers.append(prior)
        return tuple(peers)

    def retained_state_count(self) -> int:
        """Number of bounded summary entries currently retained (memory probe)."""
        return sum(len(channels) for channels in self._profiles.values()) + len(self.event_log)

    def snapshot(self, beamline_id: str | None = None) -> dict[str, Any]:
        if beamline_id is not None:
            return {
                "beamline_id": beamline_id,
                "ring_id": self.ring_of(beamline_id),
                "profile": self.profile_for(beamline_id).to_dict(),
                "recent_events": [
                    item.to_dict() for item in self.event_log if item.beamline_id == beamline_id
                ][-self._event_window_max:],
                "retained_state_count": self.retained_state_count(),
                "event_window_max": self._event_window_max,
            }
        return {
            "beamlines": [self.profile_for(bl).to_dict() for bl in sorted(self._profiles)],
            "recent_events": [item.to_dict() for item in self.event_log],
            "retained_state_count": self.retained_state_count(),
            "event_window_max": self._event_window_max,
        }


class ProtectionScopeArbiter:
    """Adjudicates mirror-local vs beamline/ring-shared protection scope."""

    def __init__(
        self,
        registry: FieldConditionRegistry | None = None,
        *,
        correlation_cycles_ns: int = 2_000_000,
    ) -> None:
        self._registry = registry or FieldConditionRegistry(
            correlation_cycles_ns=correlation_cycles_ns
        )

    @property
    def registry(self) -> FieldConditionRegistry:
        return self._registry

    def adjudicate(
        self,
        beamline_id: str,
        anomalies: Sequence[FieldAnomaly],
        *,
        mirror_keys: Sequence[str],
        ring_cycle_ns: int | None = None,
        ring_id: str | None = None,
        peer_events: Sequence[FieldAnomaly] | None = None,
    ) -> ProtectionScopeDecision:
        """Group channel signatures and decide which mirrors to isolate.

        A critical signature confined to one mirror (or a minority of the
        online mirrors) is ``mirror_local`` and that mirror is quarantined.
        A signature shared by every online mirror is a beamline/ring common
        cause: mirrors are NOT blamed; cross-beamline corroboration upgrades the
        scope to ``ring_shared``.
        """
        ring = ring_id or self._registry.ring_of(beamline_id)
        keys = tuple(mirror_keys)
        total_mirrors = max(1, len(keys))
        cycle = ring_cycle_ns

        critical = [a for a in anomalies if a.severity == SEVERITY_CRITICAL]
        by_channel: dict[str, list[FieldAnomaly]] = {}
        for anomaly in critical:
            by_channel.setdefault(anomaly.channel, []).append(anomaly)

        quarantine: set[str] = set()
        alarms: list[FieldAlarm] = []
        channels: list[str] = []
        correlated = False
        primary_scope = ProtectionScope.UNRESOLVED
        scope_reasons: list[str] = []

        for channel, channel_anomalies in sorted(by_channel.items()):
            channels.append(channel)
            affected = {a.mirror_key for a in channel_anomalies if a.mirror_key}
            minority = len(affected) <= max(1, total_mirrors // 2) and len(affected) < total_mirrors

            shared_peers: tuple[FieldAnomaly, ...] = ()
            if peer_events is not None:
                shared_peers = tuple(
                    e for e in peer_events
                    if e.channel == channel or e.kind in {a.kind for a in channel_anomalies}
                )
            else:
                probe = FieldAnomaly(
                    beamline_id=beamline_id, mirror_key="", channel=channel,
                    kind=channel_anomalies[0].kind, observed=0.0, reference=0.0, ratio=0.0,
                    ring_cycle_ns=cycle, ring_id=ring,
                )
                shared_peers = self._registry.correlated_peer_events(probe)
            if shared_peers:
                # Corroborated on another beamline of the shared ring: a common
                # cause (beam-current/top-up or site-wide condition) must not be
                # blamed on the local mirror, regardless of within-beamline count.
                correlated = True
                for anomaly in channel_anomalies:
                    alarms.append(self._alarm(ProtectionScope.RING_SHARED, anomaly, ring))
                primary_scope = ProtectionScope.RING_SHARED
                scope_reasons.append(
                    f"{channel} shared across ring beamlines "
                    f"({sorted({e.beamline_id for e in shared_peers})})"
                )
            elif minority:
                # Localized mirror fault: isolate exactly the affected mirror(s).
                for anomaly in channel_anomalies:
                    quarantine.add(anomaly.mirror_key)
                    alarms.append(self._alarm(ProtectionScope.MIRROR_LOCAL, anomaly, ring))
                primary_scope = ProtectionScope.MIRROR_LOCAL
                scope_reasons.append(
                    f"{channel} excursion confined to {sorted(affected)}"
                )
            else:
                # Every online mirror of this beamline shares the signature.
                for anomaly in channel_anomalies:
                    alarms.append(self._alarm(ProtectionScope.BEAMLINE_LOCAL, anomaly, ring))
                if primary_scope != ProtectionScope.MIRROR_LOCAL:
                    primary_scope = ProtectionScope.BEAMLINE_LOCAL
                scope_reasons.append(f"{channel} affects all {total_mirrors} online mirrors")

        # Warning-only anomalies never force isolation but remain visible.
        for anomaly in anomalies:
            if anomaly.severity != SEVERITY_CRITICAL:
                alarms.append(self._alarm(ProtectionScope.UNRESOLVED, anomaly, ring))

        # An actionable mirror isolation dominates the window-level verdict even
        # when a second channel is corroborated as a ring-wide common cause; the
        # per-alarm scopes preserve that distinction for audit.
        if quarantine:
            primary_scope = ProtectionScope.MIRROR_LOCAL

        if not anomalies:
            primary_scope = ProtectionScope.UNRESOLVED
            reason = "all field channels within the adjudicated operating envelope"
        else:
            reason = "; ".join(scope_reasons) or "field anomalies adjudicated"

        return ProtectionScopeDecision(
            beamline_id=beamline_id, scope=primary_scope, ring_id=ring,
            quarantine_mirrors=tuple(sorted(quarantine)),
            alarms=tuple(alarms), anomaly_channels=tuple(channels),
            reason=reason, cross_beamline_correlated=correlated,
        )

    @staticmethod
    def _alarm(scope: str, anomaly: FieldAnomaly, ring_id: str) -> FieldAlarm:
        return FieldAlarm(
            scope=scope, beamline_id=anomaly.beamline_id, kind=anomaly.kind,
            channel=anomaly.channel, mirror_key=anomaly.mirror_key,
            observed=anomaly.observed, reference=anomaly.reference, ratio=anomaly.ratio,
            severity=anomaly.severity,
            reason=f"{anomaly.kind} on {anomaly.mirror_key}: {anomaly.rule}",
            ring_cycle_ns=anomaly.ring_cycle_ns,
        )
