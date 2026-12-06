"""Data contracts for delayed ping quarantine records and empty-positive-safe evaluation metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class EmptyBucketStatus(str, Enum):
    """Explicit evaluation status preventing 0/0 division or misleading accuracy on imbalanced buckets."""

    OK = "OK"
    EMPTY_STREAM = "EMPTY_STREAM"
    EMPTY_POSITIVE_BUCKET = "EMPTY_POSITIVE_BUCKET"
    NO_RELEVANT_HITS = "NO_RELEVANT_HITS"


@dataclass(frozen=True)
class QuarantineRecord:
    """Persisted record of a late, future-leaking, or invalid telemetry ping."""

    quarantine_id: str
    event_id: str
    zone_id: str
    driver_id: str
    event_type: str
    event_ts: float
    ingest_ts: float
    watermark_ts: float
    lateness_sec: float
    reason_code: str
    recorded_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SafeZoneMetric:
    """Imbalance-aware zone telemetry quality metrics with explicit empty-positive semantics."""

    zone_id: str
    total_samples: int
    positive_count: int
    predicted_positive_count: int
    true_positives: int
    false_positives: int
    false_negatives: int
    status: EmptyBucketStatus
    precision: float | None
    recall: float | None
    f1: float | None
    pr_auc: float | None
    naive_accuracy: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "total_samples": self.total_samples,
            "positive_count": self.positive_count,
            "predicted_positive_count": self.predicted_positive_count,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "status": self.status.value,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "pr_auc": self.pr_auc,
            "naive_accuracy": self.naive_accuracy,
        }


@dataclass(frozen=True)
class IsolatorBatchReport:
    """Aggregated quarantine summary and empty-positive-safe metrics across zones."""

    quarantined_records: tuple[QuarantineRecord, ...] = field(default_factory=tuple)
    reason_counts: dict[str, int] = field(default_factory=dict)
    zone_metrics: dict[str, SafeZoneMetric] = field(default_factory=dict)
    empty_positive_bucket_count: int = 0
    macro_f1: float | None = None
    micro_f1: float | None = None
    global_pr_auc: float | None = None
    global_status: EmptyBucketStatus = EmptyBucketStatus.EMPTY_STREAM

    def to_dict(self) -> dict[str, Any]:
        return {
            "quarantined_count": len(self.quarantined_records),
            "reason_counts": dict(self.reason_counts),
            "empty_positive_bucket_count": self.empty_positive_bucket_count,
            "macro_f1": self.macro_f1,
            "micro_f1": self.micro_f1,
            "global_pr_auc": self.global_pr_auc,
            "global_status": self.global_status.value,
            "zone_metrics": {z: m.to_dict() for z, m in self.zone_metrics.items()},
            "quarantined_records": [r.to_dict() for r in self.quarantined_records],
        }
