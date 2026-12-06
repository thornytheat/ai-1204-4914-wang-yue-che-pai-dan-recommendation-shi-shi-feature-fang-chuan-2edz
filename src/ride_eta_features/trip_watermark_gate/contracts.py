"""Data contracts for trip watermark progression and anti-leakage time window gating."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class GateDisposition(str, Enum):
    """Mutually exclusive routing outcome for every ingested trip event."""

    VALID = "VALID"
    LATE_BEYOND_WATERMARK = "LATE_BEYOND_WATERMARK"
    FUTURE_LEAK_BLOCKED = "FUTURE_LEAK_BLOCKED"
    OUT_OF_WINDOW = "OUT_OF_WINDOW"


@dataclass(frozen=True)
class WindowSpec:
    """Half-open time window [window_start, window_end) bound to a dispatch request cutoff."""

    window_start: float
    window_end: float
    allowed_lateness_sec: float = 45.0

    def __post_init__(self) -> None:
        if self.window_end <= self.window_start:
            raise ValueError(
                f"Invalid half-open window [{self.window_start}, {self.window_end}): end must exceed start."
            )
        if self.allowed_lateness_sec < 0.0:
            raise ValueError("allowed_lateness_sec must be non-negative.")

    @property
    def duration_sec(self) -> float:
        return self.window_end - self.window_start

    def contains_half_open(self, ts: float) -> bool:
        """Return True iff ts falls inside the half-open interval [window_start, window_end)."""
        return self.window_start <= ts < self.window_end

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_start": self.window_start,
            "window_end": self.window_end,
            "duration_sec": self.duration_sec,
            "allowed_lateness_sec": self.allowed_lateness_sec,
        }


@dataclass(frozen=True)
class TripTelemetryEvent:
    """Single ride-hailing telemetry record from GPS ping, order beacon, or supply heartbeat."""

    event_id: str
    driver_id: str
    order_id: str
    zone_id: str
    district_id: str
    event_type: str
    event_ts: float
    ingest_ts: float
    completion_ts: float | None
    surge_ratio: float
    driver_wait_sec: float
    pickup_eta_sec: float
    supply_demand_gap: float
    cruising_speed_kmh: float
    trip_distance_km: float = 0.0
    route_match_label: int = 0

    def feature_vector(self) -> tuple[float, float, float, float, float]:
        return (
            float(self.surge_ratio),
            float(self.driver_wait_sec),
            float(self.pickup_eta_sec),
            float(self.supply_demand_gap),
            float(self.cruising_speed_kmh),
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TripTelemetryEvent":
        comp = raw.get("completion_ts")
        return cls(
            event_id=str(raw["event_id"]),
            driver_id=str(raw.get("driver_id", "drv_unknown")),
            order_id=str(raw.get("order_id", "ord_unknown")),
            zone_id=str(raw["zone_id"]),
            district_id=str(raw.get("district_id", "dist_unknown")),
            event_type=str(raw.get("event_type", "gps_ping")),
            event_ts=float(raw["event_ts"]),
            ingest_ts=float(raw.get("ingest_ts", raw["event_ts"])),
            completion_ts=None if comp is None else float(comp),
            surge_ratio=float(raw["surge_ratio"]),
            driver_wait_sec=float(raw["driver_wait_sec"]),
            pickup_eta_sec=float(raw["pickup_eta_sec"]),
            supply_demand_gap=float(raw["supply_demand_gap"]),
            cruising_speed_kmh=float(raw["cruising_speed_kmh"]),
            trip_distance_km=float(raw.get("trip_distance_km", 0.0)),
            route_match_label=int(raw.get("route_match_label", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WatermarkState:
    """Persisted monotonic event-time watermark state for a single geographic zone."""

    zone_id: str
    watermark_ts: float
    allowed_lateness_sec: float
    last_event_id: str
    updated_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateDecision:
    """Audit decision record for one event evaluated by the watermark gate."""

    event: TripTelemetryEvent
    disposition: GateDisposition
    reason_code: str
    effective_watermark_ts: float
    lateness_sec: float
    in_half_open_window: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event.event_id,
            "zone_id": self.event.zone_id,
            "event_ts": self.event.event_ts,
            "completion_ts": self.event.completion_ts,
            "disposition": self.disposition.value,
            "reason_code": self.reason_code,
            "effective_watermark_ts": self.effective_watermark_ts,
            "lateness_sec": round(self.lateness_sec, 6),
            "in_half_open_window": self.in_half_open_window,
        }


@dataclass(frozen=True)
class WatermarkGateBatchResult:
    """Partitioned output of evaluating a telemetry stream against a cutoff window."""

    window: WindowSpec
    request_cutoff_ts: float
    valid_events: tuple[TripTelemetryEvent, ...] = field(default_factory=tuple)
    late_decisions: tuple[GateDecision, ...] = field(default_factory=tuple)
    future_blocked_decisions: tuple[GateDecision, ...] = field(default_factory=tuple)
    out_of_window_decisions: tuple[GateDecision, ...] = field(default_factory=tuple)
    all_decisions: tuple[GateDecision, ...] = field(default_factory=tuple)
    zone_watermarks: dict[str, float] = field(default_factory=dict)

    @property
    def ingested_total(self) -> int:
        return len(self.all_decisions)

    def conservation_holds(self) -> bool:
        return self.ingested_total == (
            len(self.valid_events)
            + len(self.late_decisions)
            + len(self.future_blocked_decisions)
            + len(self.out_of_window_decisions)
        )

    def summary_dict(self) -> dict[str, Any]:
        return {
            "request_cutoff_ts": self.request_cutoff_ts,
            "window": self.window.to_dict(),
            "ingested_total": self.ingested_total,
            "valid_count": len(self.valid_events),
            "late_count": len(self.late_decisions),
            "future_blocked_count": len(self.future_blocked_decisions),
            "out_of_window_count": len(self.out_of_window_decisions),
            "conservation_ok": self.conservation_holds(),
            "zone_watermarks": dict(self.zone_watermarks),
        }
