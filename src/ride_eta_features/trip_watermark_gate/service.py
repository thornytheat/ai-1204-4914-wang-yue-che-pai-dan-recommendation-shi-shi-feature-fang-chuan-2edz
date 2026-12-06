"""Public facade service for trip watermark gating and half-open window routing."""

from __future__ import annotations

from typing import Any, Sequence

from ride_eta_features.core.watermark_wal_db import WatermarkWalStore
from ride_eta_features.trip_watermark_gate.contracts import (
    TripTelemetryEvent,
    WatermarkGateBatchResult,
    WatermarkState,
    WindowSpec,
)
from ride_eta_features.trip_watermark_gate.watermark_engine import WatermarkEngine


class TripWatermarkGateService:
    """Public service facade exposing anti-leakage watermark gating over SQLite WAL."""

    def __init__(self, store: WatermarkWalStore, default_allowed_lateness_sec: float = 45.0) -> None:
        self._store = store
        self._engine = WatermarkEngine(store)
        self._default_allowed_lateness_sec = float(default_allowed_lateness_sec)

    def seed_watermarks(
        self,
        initial_watermarks: dict[str, float],
        allowed_lateness_sec: float | None = None,
    ) -> dict[str, WatermarkState]:
        """Seed or advance zone watermarks before stream evaluation."""
        grace = (
            self._default_allowed_lateness_sec
            if allowed_lateness_sec is None
            else float(allowed_lateness_sec)
        )
        seeded: dict[str, WatermarkState] = {}
        for zone_id, wm_ts in sorted(initial_watermarks.items()):
            seeded[zone_id] = self._engine.advance_zone_watermark(
                zone_id=zone_id,
                candidate_ts=float(wm_ts),
                allowed_lateness_sec=grace,
                event_id="seed_watermark",
            )
        return seeded

    def gate_stream(
        self,
        events: Sequence[TripTelemetryEvent | dict[str, Any]],
        request_cutoff_ts: float,
        window_sec: float = 300.0,
        allowed_lateness_sec: float | None = None,
        initial_watermarks: dict[str, float] | None = None,
        persist_watermark: bool = True,
    ) -> WatermarkGateBatchResult:
        """Gate raw or typed trip events against [cutoff - window_sec, cutoff) and persisted watermarks."""
        grace = (
            self._default_allowed_lateness_sec
            if allowed_lateness_sec is None
            else float(allowed_lateness_sec)
        )
        if initial_watermarks:
            self.seed_watermarks(initial_watermarks, allowed_lateness_sec=grace)

        window = WindowSpec(
            window_start=float(request_cutoff_ts) - float(window_sec),
            window_end=float(request_cutoff_ts),
            allowed_lateness_sec=grace,
        )
        parsed = [
            ev if isinstance(ev, TripTelemetryEvent) else TripTelemetryEvent.from_dict(ev)
            for ev in events
        ]
        return self._engine.evaluate_stream(
            events=parsed,
            window=window,
            request_cutoff_ts=float(request_cutoff_ts),
            persist_watermark=persist_watermark,
        )

    def get_watermarks(self) -> dict[str, dict[str, Any]]:
        """Return all persisted zone watermarks as plain dictionaries."""
        return {z: st.to_dict() for z, st in self._engine.list_zone_watermarks().items()}

    def get_zone_watermark(self, zone_id: str) -> WatermarkState | None:
        return self._engine.get_zone_watermark(zone_id)

    def partition_adjacent(
        self,
        events: Sequence[TripTelemetryEvent | dict[str, Any]],
        boundaries: list[float],
    ) -> dict[str, list[TripTelemetryEvent]]:
        """Slice events into consecutive half-open intervals [b_i, b_{i+1}) without double counting."""
        parsed = [
            ev if isinstance(ev, TripTelemetryEvent) else TripTelemetryEvent.from_dict(ev)
            for ev in events
        ]
        return self._engine.partition_adjacent_windows(parsed, boundaries)
