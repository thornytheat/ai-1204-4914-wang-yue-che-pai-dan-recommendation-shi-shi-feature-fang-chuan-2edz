"""Public facade service for delayed ping quarantine registration and safe telemetry evaluation."""

from __future__ import annotations

from typing import Any, Sequence

from ride_eta_features.core.watermark_wal_db import WatermarkWalStore
from ride_eta_features.delayed_ping_isolator.contracts import (
    IsolatorBatchReport,
    QuarantineRecord,
    SafeZoneMetric,
)
from ride_eta_features.delayed_ping_isolator.isolator_engine import DelayedPingIsolatorEngine
from ride_eta_features.trip_watermark_gate.contracts import (
    GateDecision,
    GateDisposition,
    WatermarkGateBatchResult,
)


class DelayedPingIsolatorService:
    """Public service managing SQLite WAL quarantine storage and empty-positive-safe evaluation."""

    def __init__(self, store: WatermarkWalStore) -> None:
        self._store = store
        self._engine = DelayedPingIsolatorEngine(store)

    def quarantine_from_gate(
        self,
        gate_result: WatermarkGateBatchResult,
        threshold: float = 0.5,
    ) -> IsolatorBatchReport:
        """Persist non-valid gate decisions and evaluate per-zone match telemetry safely."""
        rejected: list[GateDecision] = [
            *gate_result.late_decisions,
            *gate_result.future_blocked_decisions,
            *gate_result.out_of_window_decisions,
        ]
        recorded = self._engine.persist_decisions(rejected)

        zone_eval_data: dict[str, tuple[list[int], list[float]]] = {}
        for decision in gate_result.all_decisions:
            ev = decision.event
            bucket = zone_eval_data.setdefault(ev.zone_id, ([], []))
            # Derive deterministic proxy score from pickup_eta_sec and surge_ratio for online audit.
            proxy_score = 1.0 if decision.disposition is GateDisposition.VALID and ev.pickup_eta_sec <= 260.0 else 0.15
            bucket[0].append(int(ev.route_match_label))
            bucket[1].append(proxy_score)

        return self._engine.summarize_batch(recorded, zone_eval_data, threshold=threshold)

    def record_decisions(self, decisions: Sequence[GateDecision]) -> list[QuarantineRecord]:
        """Persist explicit rejected gate decisions directly into SQLite WAL."""
        return self._engine.persist_decisions(decisions)

    def evaluate_bucket(
        self,
        zone_id: str,
        labels: Sequence[int],
        scores: Sequence[float],
        threshold: float = 0.5,
    ) -> SafeZoneMetric:
        """Evaluate one zone's binary telemetry predictions with empty-positive safety."""
        return self._engine.evaluate_zone_bucket(zone_id, labels, scores, threshold=threshold)

    def list_quarantined(
        self,
        zone_id: str | None = None,
        reason_code: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """List persisted quarantine records from SQLite WAL."""
        return [r.to_dict() for r in self._engine.query_quarantined(zone_id, reason_code, limit)]

    def reason_breakdown(self) -> dict[str, int]:
        """Aggregate persisted quarantine counts grouped by reason code."""
        rows = self._engine.query_quarantined(limit=10000)
        counts: dict[str, int] = {}
        for rec in rows:
            counts[rec.reason_code] = counts.get(rec.reason_code, 0) + 1
        return counts
