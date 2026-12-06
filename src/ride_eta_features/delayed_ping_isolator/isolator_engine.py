"""SQLite WAL quarantine persistence and empty-positive-safe metric computation engine."""

from __future__ import annotations

import json
from typing import Iterable, Sequence

from ride_eta_features.core.watermark_wal_db import WatermarkWalStore, canonical_digest
from ride_eta_features.delayed_ping_isolator.contracts import (
    EmptyBucketStatus,
    IsolatorBatchReport,
    QuarantineRecord,
    SafeZoneMetric,
)
from ride_eta_features.trip_watermark_gate.contracts import GateDecision, GateDisposition


class DelayedPingIsolatorEngine:
    """Persists rejected pings into SQLite WAL and computes zero-division-safe quality stats."""

    def __init__(self, store: WatermarkWalStore) -> None:
        self._store = store

    def _build_quarantine_id(self, decision: GateDecision) -> str:
        digest = canonical_digest(
            {
                "event_id": decision.event.event_id,
                "zone_id": decision.event.zone_id,
                "event_ts": decision.event.event_ts,
                "reason_code": decision.reason_code,
            }
        )
        return f"qr_{digest[:16]}"

    def persist_decisions(self, decisions: Iterable[GateDecision]) -> list[QuarantineRecord]:
        """Idempotently persist late, future-blocked, or out-of-window events into SQLite WAL."""
        recorded: list[QuarantineRecord] = []
        now_ts = self._store.now_ts()
        with self._store.connection() as conn:
            for decision in decisions:
                if decision.disposition is GateDisposition.VALID:
                    continue
                qid = self._build_quarantine_id(decision)
                ev = decision.event
                payload_str = json.dumps(ev.to_dict(), sort_keys=True, ensure_ascii=False)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO quarantined_pings (
                        quarantine_id, event_id, zone_id, driver_id, event_type,
                        event_ts, ingest_ts, watermark_ts, lateness_sec, reason_code,
                        payload_json, recorded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        qid,
                        ev.event_id,
                        ev.zone_id,
                        ev.driver_id,
                        ev.event_type,
                        ev.event_ts,
                        ev.ingest_ts,
                        decision.effective_watermark_ts,
                        round(decision.lateness_sec, 6),
                        decision.reason_code,
                        payload_str,
                        now_ts,
                    ),
                )
                recorded.append(
                    QuarantineRecord(
                        quarantine_id=qid,
                        event_id=ev.event_id,
                        zone_id=ev.zone_id,
                        driver_id=ev.driver_id,
                        event_type=ev.event_type,
                        event_ts=ev.event_ts,
                        ingest_ts=ev.ingest_ts,
                        watermark_ts=decision.effective_watermark_ts,
                        lateness_sec=round(decision.lateness_sec, 6),
                        reason_code=decision.reason_code,
                        recorded_at=now_ts,
                    )
                )
        return recorded

    def query_quarantined(
        self,
        zone_id: str | None = None,
        reason_code: str | None = None,
        limit: int = 200,
    ) -> list[QuarantineRecord]:
        """Query persisted quarantine rows optionally filtered by zone or reason code."""
        clauses: list[str] = []
        params: list[object] = []
        if zone_id is not None:
            clauses.append("zone_id = ?")
            params.append(zone_id)
        if reason_code is not None:
            clauses.append("reason_code = ?")
            params.append(reason_code)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with self._store.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT quarantine_id, event_id, zone_id, driver_id, event_type,
                       event_ts, ingest_ts, watermark_ts, lateness_sec, reason_code, recorded_at
                FROM quarantined_pings
                {where_sql}
                ORDER BY event_ts DESC, quarantine_id ASC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        return [
            QuarantineRecord(
                quarantine_id=str(r["quarantine_id"]),
                event_id=str(r["event_id"]),
                zone_id=str(r["zone_id"]),
                driver_id=str(r["driver_id"]),
                event_type=str(r["event_type"]),
                event_ts=float(r["event_ts"]),
                ingest_ts=float(r["ingest_ts"]),
                watermark_ts=float(r["watermark_ts"]),
                lateness_sec=float(r["lateness_sec"]),
                reason_code=str(r["reason_code"]),
                recorded_at=float(r["recorded_at"]),
            )
            for r in rows
        ]

    @staticmethod
    def compute_pr_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
        """Compute exact average-precision PR-AUC without division by zero on empty positives."""
        if len(labels) != len(scores) or not labels:
            return None
        total_pos = sum(1 for y in labels if y > 0)
        if total_pos == 0:
            return None
        ranked = sorted(zip(scores, labels), key=lambda pair: pair[0], reverse=True)
        tp = 0
        fp = 0
        prev_recall = 0.0
        area = 0.0
        for _, label in ranked:
            if label > 0:
                tp += 1
            else:
                fp += 1
            precision = tp / (tp + fp)
            recall = tp / total_pos
            if recall > prev_recall:
                area += precision * (recall - prev_recall)
                prev_recall = recall
        return round(area, 6)

    def evaluate_zone_bucket(
        self,
        zone_id: str,
        labels: Sequence[int],
        scores: Sequence[float],
        threshold: float = 0.5,
    ) -> SafeZoneMetric:
        """Compute precision, recall, F1, and PR-AUC safely when positives or predictions are empty."""
        if len(labels) != len(scores):
            raise ValueError("labels and scores must have equal length.")
        total = len(labels)
        if total == 0:
            return SafeZoneMetric(
                zone_id=zone_id,
                total_samples=0,
                positive_count=0,
                predicted_positive_count=0,
                true_positives=0,
                false_positives=0,
                false_negatives=0,
                status=EmptyBucketStatus.EMPTY_STREAM,
                precision=None,
                recall=None,
                f1=None,
                pr_auc=None,
                naive_accuracy=None,
            )

        preds = [1 if s >= threshold else 0 for s in scores]
        positives = sum(1 for y in labels if y > 0)
        pred_pos = sum(preds)
        tp = sum(1 for y, p in zip(labels, preds) if y > 0 and p == 1)
        fp = sum(1 for y, p in zip(labels, preds) if y <= 0 and p == 1)
        fn = sum(1 for y, p in zip(labels, preds) if y > 0 and p == 0)
        tn = total - tp - fp - fn
        naive_acc = round((tp + tn) / total, 6)

        if positives == 0:
            return SafeZoneMetric(
                zone_id=zone_id,
                total_samples=total,
                positive_count=0,
                predicted_positive_count=pred_pos,
                true_positives=0,
                false_positives=fp,
                false_negatives=0,
                status=EmptyBucketStatus.EMPTY_POSITIVE_BUCKET,
                precision=0.0 if pred_pos > 0 else None,
                recall=None,
                f1=None,
                pr_auc=None,
                naive_accuracy=naive_acc,
            )

        if pred_pos == 0:
            return SafeZoneMetric(
                zone_id=zone_id,
                total_samples=total,
                positive_count=positives,
                predicted_positive_count=0,
                true_positives=0,
                false_positives=0,
                false_negatives=fn,
                status=EmptyBucketStatus.NO_RELEVANT_HITS,
                precision=0.0,
                recall=0.0,
                f1=0.0,
                pr_auc=self.compute_pr_auc(labels, scores),
                naive_accuracy=naive_acc,
            )

        precision = tp / pred_pos
        recall = tp / positives
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
        return SafeZoneMetric(
            zone_id=zone_id,
            total_samples=total,
            positive_count=positives,
            predicted_positive_count=pred_pos,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            status=EmptyBucketStatus.OK,
            precision=round(precision, 6),
            recall=round(recall, 6),
            f1=round(f1, 6),
            pr_auc=self.compute_pr_auc(labels, scores),
            naive_accuracy=naive_acc,
        )

    def summarize_batch(
        self,
        recorded: Sequence[QuarantineRecord],
        zone_eval_data: dict[str, tuple[list[int], list[float]]],
        threshold: float = 0.5,
    ) -> IsolatorBatchReport:
        """Build full isolator report with reason breakdown and macro/micro empty-safe metrics."""
        reason_counts: dict[str, int] = {}
        for rec in recorded:
            reason_counts[rec.reason_code] = reason_counts.get(rec.reason_code, 0) + 1

        zone_metrics: dict[str, SafeZoneMetric] = {}
        empty_pos_buckets = 0
        valid_f1s: list[float] = []
        all_labels: list[int] = []
        all_scores: list[float] = []

        for zone_id in sorted(zone_eval_data):
            labels, scores = zone_eval_data[zone_id]
            metric = self.evaluate_zone_bucket(zone_id, labels, scores, threshold=threshold)
            zone_metrics[zone_id] = metric
            if metric.status is EmptyBucketStatus.EMPTY_POSITIVE_BUCKET:
                empty_pos_buckets += 1
            if metric.f1 is not None:
                valid_f1s.append(metric.f1)
            all_labels.extend(labels)
            all_scores.extend(scores)

        global_metric = self.evaluate_zone_bucket("__global__", all_labels, all_scores, threshold=threshold)
        macro_f1 = round(sum(valid_f1s) / len(valid_f1s), 6) if valid_f1s else None
        return IsolatorBatchReport(
            quarantined_records=tuple(recorded),
            reason_counts=reason_counts,
            zone_metrics=zone_metrics,
            empty_positive_bucket_count=empty_pos_buckets,
            macro_f1=macro_f1,
            micro_f1=global_metric.f1,
            global_pr_auc=global_metric.pr_auc,
            global_status=global_metric.status,
        )
