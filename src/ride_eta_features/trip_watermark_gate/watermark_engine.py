"""Core watermark progression, half-open window filtering, and future-leakage blocking engine."""

from __future__ import annotations

import math
from typing import Iterable

from ride_eta_features.core.watermark_wal_db import WatermarkWalStore
from ride_eta_features.trip_watermark_gate.contracts import (
    GateDecision,
    GateDisposition,
    TripTelemetryEvent,
    WatermarkGateBatchResult,
    WatermarkState,
    WindowSpec,
)


class WatermarkEngine:
    """Enforces monotonic per-zone event-time watermarks, half-open [start, end) slicing, and anti-leakage."""

    def __init__(self, store: WatermarkWalStore) -> None:
        self._store = store

    def get_zone_watermark(self, zone_id: str) -> WatermarkState | None:
        with self._store.connection() as conn:
            row = conn.execute(
                """
                SELECT zone_id, watermark_ts, allowed_lateness_sec, last_event_id, updated_at
                FROM zone_watermarks
                WHERE zone_id = ?
                """,
                (zone_id,),
            ).fetchone()
        if row is None:
            return None
        return WatermarkState(
            zone_id=str(row["zone_id"]),
            watermark_ts=float(row["watermark_ts"]),
            allowed_lateness_sec=float(row["allowed_lateness_sec"]),
            last_event_id=str(row["last_event_id"]),
            updated_at=float(row["updated_at"]),
        )

    def list_zone_watermarks(self) -> dict[str, WatermarkState]:
        with self._store.connection() as conn:
            rows = conn.execute(
                """
                SELECT zone_id, watermark_ts, allowed_lateness_sec, last_event_id, updated_at
                FROM zone_watermarks
                ORDER BY zone_id ASC
                """
            ).fetchall()
        return {
            str(r["zone_id"]): WatermarkState(
                zone_id=str(r["zone_id"]),
                watermark_ts=float(r["watermark_ts"]),
                allowed_lateness_sec=float(r["allowed_lateness_sec"]),
                last_event_id=str(r["last_event_id"]),
                updated_at=float(r["updated_at"]),
            )
            for r in rows
        }

    def advance_zone_watermark(
        self,
        zone_id: str,
        candidate_ts: float,
        allowed_lateness_sec: float,
        event_id: str,
    ) -> WatermarkState:
        """Monotonically advance and persist a zone's watermark in SQLite WAL."""
        now_ts = self._store.now_ts()
        with self._store.connection() as conn:
            row = conn.execute(
                "SELECT watermark_ts, allowed_lateness_sec, last_event_id, updated_at FROM zone_watermarks WHERE zone_id = ?",
                (zone_id,),
            ).fetchone()
            if row is None:
                new_wm = float(candidate_ts)
                last_id = event_id
                conn.execute(
                    """
                    INSERT INTO zone_watermarks (zone_id, watermark_ts, allowed_lateness_sec, last_event_id, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (zone_id, new_wm, float(allowed_lateness_sec), last_id, now_ts),
                )
            else:
                prev_wm = float(row["watermark_ts"])
                if candidate_ts > prev_wm:
                    new_wm = float(candidate_ts)
                    last_id = event_id
                else:
                    new_wm = prev_wm
                    last_id = str(row["last_event_id"])
                conn.execute(
                    """
                    UPDATE zone_watermarks
                    SET watermark_ts = ?, allowed_lateness_sec = ?, last_event_id = ?, updated_at = ?
                    WHERE zone_id = ?
                    """,
                    (new_wm, float(allowed_lateness_sec), last_id, now_ts, zone_id),
                )
        return WatermarkState(
            zone_id=zone_id,
            watermark_ts=new_wm,
            allowed_lateness_sec=float(allowed_lateness_sec),
            last_event_id=last_id,
            updated_at=now_ts,
        )

    @staticmethod
    def _late_reason_for_type(event_type: str) -> str:
        mapping = {
            "gps_ping": "LATE_GPS_PING",
            "order_beacon": "EXPIRED_ORDER_BEACON",
            "supply_heartbeat": "STALE_SUPPLY_HEARTBEAT",
        }
        return mapping.get(event_type, "LATE_GPS_PING")

    @staticmethod
    def _is_finite_telemetry(event: TripTelemetryEvent) -> bool:
        values = (
            event.event_ts,
            event.ingest_ts,
            event.surge_ratio,
            event.driver_wait_sec,
            event.pickup_eta_sec,
            event.supply_demand_gap,
            event.cruising_speed_kmh,
        )
        return all(math.isfinite(v) for v in values)

    def evaluate_event(
        self,
        event: TripTelemetryEvent,
        window: WindowSpec,
        request_cutoff_ts: float,
        persist_watermark: bool = True,
    ) -> GateDecision:
        """Classify one event with strict anti-leakage and half-open [start, end) window semantics."""
        existing = self.get_zone_watermark(event.zone_id)
        current_wm = existing.watermark_ts if existing is not None else window.window_start

        if not self._is_finite_telemetry(event):
            return GateDecision(
                event=event,
                disposition=GateDisposition.LATE_BEYOND_WATERMARK,
                reason_code="INVALID_TELEMETRY",
                effective_watermark_ts=current_wm,
                lateness_sec=0.0,
                in_half_open_window=False,
            )

        # Anti-leakage check: block future event_ts or future completion_ts strictly beyond cutoff.
        if event.event_ts > request_cutoff_ts:
            return GateDecision(
                event=event,
                disposition=GateDisposition.FUTURE_LEAK_BLOCKED,
                reason_code="FUTURE_TIMESTAMP_LEAK",
                effective_watermark_ts=current_wm,
                lateness_sec=request_cutoff_ts - event.event_ts,
                in_half_open_window=False,
            )
        if event.completion_ts is not None and event.completion_ts > request_cutoff_ts:
            return GateDecision(
                event=event,
                disposition=GateDisposition.FUTURE_LEAK_BLOCKED,
                reason_code="FUTURE_COMPLETION_LEAK",
                effective_watermark_ts=current_wm,
                lateness_sec=request_cutoff_ts - event.completion_ts,
                in_half_open_window=window.contains_half_open(event.event_ts),
            )

        # Strict half-open interval [window_start, window_end) check.
        in_window = window.contains_half_open(event.event_ts)
        if not in_window:
            return GateDecision(
                event=event,
                disposition=GateDisposition.OUT_OF_WINDOW,
                reason_code="OUT_OF_WINDOW_EVENT",
                effective_watermark_ts=current_wm,
                lateness_sec=max(0.0, current_wm - event.event_ts),
                in_half_open_window=False,
            )

        # Watermark lateness check relative to persisted zone watermark.
        lateness = max(0.0, current_wm - event.event_ts)
        if existing is not None and event.event_ts < (current_wm - window.allowed_lateness_sec):
            return GateDecision(
                event=event,
                disposition=GateDisposition.LATE_BEYOND_WATERMARK,
                reason_code=self._late_reason_for_type(event.event_type),
                effective_watermark_ts=current_wm,
                lateness_sec=lateness,
                in_half_open_window=True,
            )

        # Valid event: advance monotonic watermark capped by request_cutoff_ts.
        capped_ts = min(event.event_ts, request_cutoff_ts)
        if persist_watermark:
            updated = self.advance_zone_watermark(
                zone_id=event.zone_id,
                candidate_ts=capped_ts,
                allowed_lateness_sec=window.allowed_lateness_sec,
                event_id=event.event_id,
            )
            effective_wm = updated.watermark_ts
        else:
            effective_wm = max(current_wm, capped_ts)

        return GateDecision(
            event=event,
            disposition=GateDisposition.VALID,
            reason_code="ACCEPTED_IN_WINDOW",
            effective_watermark_ts=effective_wm,
            lateness_sec=lateness,
            in_half_open_window=True,
        )

    def evaluate_stream(
        self,
        events: Iterable[TripTelemetryEvent],
        window: WindowSpec,
        request_cutoff_ts: float,
        persist_watermark: bool = True,
    ) -> WatermarkGateBatchResult:
        """Evaluate an entire telemetry batch and preserve exact event conservation."""
        valid_list: list[TripTelemetryEvent] = []
        late_list: list[GateDecision] = []
        future_list: list[GateDecision] = []
        out_list: list[GateDecision] = []
        all_list: list[GateDecision] = []

        for event in events:
            decision = self.evaluate_event(
                event=event,
                window=window,
                request_cutoff_ts=request_cutoff_ts,
                persist_watermark=persist_watermark,
            )
            all_list.append(decision)
            if decision.disposition is GateDisposition.VALID:
                valid_list.append(event)
            elif decision.disposition is GateDisposition.LATE_BEYOND_WATERMARK:
                late_list.append(decision)
            elif decision.disposition is GateDisposition.FUTURE_LEAK_BLOCKED:
                future_list.append(decision)
            else:
                out_list.append(decision)

        persisted = {z: st.watermark_ts for z, st in self.list_zone_watermarks().items()}
        return WatermarkGateBatchResult(
            window=window,
            request_cutoff_ts=request_cutoff_ts,
            valid_events=tuple(valid_list),
            late_decisions=tuple(late_list),
            future_blocked_decisions=tuple(future_list),
            out_of_window_decisions=tuple(out_list),
            all_decisions=tuple(all_list),
            zone_watermarks=persisted,
        )

    @staticmethod
    def partition_adjacent_windows(
        events: Iterable[TripTelemetryEvent],
        boundaries: list[float],
    ) -> dict[str, list[TripTelemetryEvent]]:
        """Partition events across consecutive half-open intervals [b_i, b_{i+1}) with zero overlap."""
        if len(boundaries) < 2:
            raise ValueError("At least two timestamps are required to form adjacent half-open windows.")
        for idx in range(len(boundaries) - 1):
            if boundaries[idx + 1] <= boundaries[idx]:
                raise ValueError("Window boundaries must be strictly increasing.")
        buckets: dict[str, list[TripTelemetryEvent]] = {
            f"[{boundaries[i]},{boundaries[i + 1]})": [] for i in range(len(boundaries) - 1)
        }
        event_list = list(events)
        for idx in range(len(boundaries) - 1):
            spec = WindowSpec(window_start=boundaries[idx], window_end=boundaries[idx + 1])
            label = f"[{boundaries[idx]},{boundaries[idx + 1]})"
            for event in event_list:
                if spec.contains_half_open(event.event_ts):
                    buckets[label].append(event)
        return buckets
