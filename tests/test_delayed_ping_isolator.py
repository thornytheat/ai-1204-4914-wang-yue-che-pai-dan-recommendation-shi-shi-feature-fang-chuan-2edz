"""Unit tests for M2 delayed_ping_isolator covering  empty-positive safety and SQLite WAL quarantine."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ride_eta_features.core.watermark_wal_db import WatermarkWalStore
from ride_eta_features.delayed_ping_isolator.contracts import EmptyBucketStatus
from ride_eta_features.delayed_ping_isolator.service import DelayedPingIsolatorService
from ride_eta_features.trip_watermark_gate.contracts import TripTelemetryEvent
from ride_eta_features.trip_watermark_gate.service import TripWatermarkGateService


def _build_event(
    event_id: str,
    zone_id: str,
    event_ts: float,
    event_type: str = "gps_ping",
    completion_ts: float | None = None,
    label: int = 0,
) -> TripTelemetryEvent:
    return TripTelemetryEvent(
        event_id=event_id,
        driver_id="drv_201",
        order_id="ord_201",
        zone_id=zone_id,
        district_id="dist_haidian",
        event_type=event_type,
        event_ts=event_ts,
        ingest_ts=event_ts + 2.0,
        completion_ts=completion_ts,
        surge_ratio=1.25,
        driver_wait_sec=52.0,
        pickup_eta_sec=200.0,
        supply_demand_gap=-0.1,
        cruising_speed_kmh=28.0,
        trip_distance_km=7.2,
        route_match_label=label,
    )


class TestDelayedPingIsolator(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "quarantine.sqlite3"
        self.store = WatermarkWalStore(self.db_path)
        self.gate = TripWatermarkGateService(self.store, default_allowed_lateness_sec=45.0)
        self.isolator = DelayedPingIsolatorService(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_empty_positive_bucket_safe_metrics(self) -> None:
        """All-negative bucket never divides by zero and emits EMPTY_POSITIVE_BUCKET instead of fake high score."""
        metric = self.isolator.evaluate_bucket(
            zone_id="zone_all_negative",
            labels=[0, 0, 0, 0, 0],
            scores=[0.1, 0.2, 0.3, 0.15, 0.05],
            threshold=0.5,
        )
        self.assertEqual(metric.status, EmptyBucketStatus.EMPTY_POSITIVE_BUCKET)
        self.assertIsNone(metric.recall)
        self.assertIsNone(metric.f1)
        self.assertIsNone(metric.pr_auc)
        self.assertEqual(metric.naive_accuracy, 1.0)

    def test_no_relevant_hits_zero_predicted_positives_safe(self) -> None:
        """When positives exist but zero predictions cross threshold, precision/recall/F1 are 0.0 without ZeroDivisionError."""
        metric = self.isolator.evaluate_bucket(
            zone_id="zone_no_hits",
            labels=[1, 0, 1, 0],
            scores=[0.4, 0.2, 0.3, 0.1],
            threshold=0.5,
        )
        self.assertEqual(metric.status, EmptyBucketStatus.NO_RELEVANT_HITS)
        self.assertEqual(metric.precision, 0.0)
        self.assertEqual(metric.recall, 0.0)
        self.assertEqual(metric.f1, 0.0)
        self.assertIsNotNone(metric.pr_auc)
        assert metric.pr_auc is not None
        self.assertGreater(metric.pr_auc, 0.8)

    def test_empty_stream_returns_explicit_empty_status(self) -> None:
        """Empty label/score arrays return EMPTY_STREAM with None metrics."""
        metric = self.isolator.evaluate_bucket(zone_id="zone_empty", labels=[], scores=[])
        self.assertEqual(metric.status, EmptyBucketStatus.EMPTY_STREAM)
        self.assertEqual(metric.total_samples, 0)
        self.assertIsNone(metric.f1)
        self.assertIsNone(metric.pr_auc)

    def test_normal_imbalanced_bucket_computes_exact_f1_and_pr_auc(self) -> None:
        """Verify precision, recall, F1, and PR-AUC on a mixed positive/negative zone bucket."""
        metric = self.isolator.evaluate_bucket(
            zone_id="zone_cbd_01",
            labels=[1, 1, 0, 0],
            scores=[0.95, 0.70, 0.60, 0.10],
            threshold=0.5,
        )
        self.assertEqual(metric.status, EmptyBucketStatus.OK)
        self.assertAlmostEqual(metric.precision or 0.0, 2.0 / 3.0, places=5)
        self.assertAlmostEqual(metric.recall or 0.0, 1.0, places=5)
        self.assertAlmostEqual(metric.f1 or 0.0, 0.8, places=5)
        self.assertAlmostEqual(metric.pr_auc or 0.0, 1.0, places=5)

    def test_quarantine_persists_late_and_future_events_idempotently(self) -> None:
        """Replaying identical late/future events does not create duplicate quarantine rows in SQLite WAL."""
        cutoff = 1733300600.0
        self.gate.seed_watermarks({"zone_cbd_01": 1733300560.0}, allowed_lateness_sec=45.0)
        events = [
            _build_event("e_late", "zone_cbd_01", 1733300480.0, event_type="gps_ping", label=0),
            _build_event("e_stale_hb", "zone_cbd_01", 1733300470.0, event_type="supply_heartbeat", label=0),
            _build_event("e_future", "zone_cbd_01", 1733300620.0, event_type="order_beacon", label=0),
            _build_event("e_ok", "zone_cbd_01", 1733300570.0, event_type="gps_ping", label=0),
        ]
        gate_res = self.gate.gate_stream(events, request_cutoff_ts=cutoff)
        report1 = self.isolator.quarantine_from_gate(gate_res)
        report2 = self.isolator.quarantine_from_gate(gate_res)

        self.assertEqual(len(report1.quarantined_records), 3)
        self.assertEqual(len(report2.quarantined_records), 3)
        self.assertEqual(report1.empty_positive_bucket_count, 1)
        persisted = self.isolator.list_quarantined(zone_id="zone_cbd_01")
        self.assertEqual(len(persisted), 3)
        self.assertEqual(
            self.isolator.reason_breakdown(),
            {
                "LATE_GPS_PING": 1,
                "STALE_SUPPLY_HEARTBEAT": 1,
                "FUTURE_TIMESTAMP_LEAK": 1,
            },
        )

    def test_query_quarantined_filters_by_zone_and_reason(self) -> None:
        """Filtering quarantine rows by zone_id and reason_code returns exact matching records."""
        cutoff = 1733300600.0
        self.gate.seed_watermarks({"zone_a": 1733300560.0, "zone_b": 1733300560.0})
        events = [
            _build_event("ea_late", "zone_a", 1733300480.0, event_type="gps_ping"),
            _build_event("eb_comp", "zone_b", 1733300555.0, completion_ts=1733300700.0),
        ]
        gate_res = self.gate.gate_stream(events, request_cutoff_ts=cutoff)
        self.isolator.quarantine_from_gate(gate_res)

        zone_a_rows = self.isolator.list_quarantined(zone_id="zone_a")
        comp_rows = self.isolator.list_quarantined(reason_code="FUTURE_COMPLETION_LEAK")
        self.assertEqual(len(zone_a_rows), 1)
        self.assertEqual(zone_a_rows[0]["event_id"], "ea_late")
        self.assertEqual(len(comp_rows), 1)
        self.assertEqual(comp_rows[0]["event_id"], "eb_comp")


if __name__ == "__main__":
    unittest.main()
