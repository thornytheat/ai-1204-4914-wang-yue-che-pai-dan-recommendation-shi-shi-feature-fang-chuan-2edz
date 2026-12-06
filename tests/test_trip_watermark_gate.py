"""Unit tests for M1 trip_watermark_gate covering  half-open boundaries and  anti-leakage."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ride_eta_features.core.watermark_wal_db import WatermarkWalStore
from ride_eta_features.trip_watermark_gate.contracts import GateDisposition, TripTelemetryEvent
from ride_eta_features.trip_watermark_gate.service import TripWatermarkGateService


def _make_event(
    event_id: str,
    zone_id: str = "zone_cbd_01",
    event_ts: float = 1733300500.0,
    completion_ts: float | None = None,
    event_type: str = "gps_ping",
    surge_ratio: float = 1.4,
) -> TripTelemetryEvent:
    return TripTelemetryEvent(
        event_id=event_id,
        driver_id="drv_101",
        order_id="ord_101",
        zone_id=zone_id,
        district_id="dist_chaoyang",
        event_type=event_type,
        event_ts=event_ts,
        ingest_ts=event_ts + 1.0,
        completion_ts=completion_ts,
        surge_ratio=surge_ratio,
        driver_wait_sec=45.0,
        pickup_eta_sec=210.0,
        supply_demand_gap=-0.2,
        cruising_speed_kmh=24.0,
        trip_distance_km=6.0,
        route_match_label=1,
    )


class TestTripWatermarkGate(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "wm.sqlite3"
        self.store = WatermarkWalStore(self.db_path)
        self.service = TripWatermarkGateService(self.store, default_allowed_lateness_sec=45.0)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_half_open_window_boundary(self) -> None:
        """Adjacent half-open windows [start, end) partition boundary events with zero overlap."""
        events = [
            _make_event("e_start", event_ts=1000.0),
            _make_event("e_mid", event_ts=1150.0),
            _make_event("e_boundary", event_ts=1300.0),
            _make_event("e_next_mid", event_ts=1450.0),
            _make_event("e_end_excl", event_ts=1600.0),
        ]
        buckets = self.service.partition_adjacent(events, [1000.0, 1300.0, 1600.0])
        first_ids = [e.event_id for e in buckets["[1000.0,1300.0)"]]
        second_ids = [e.event_id for e in buckets["[1300.0,1600.0)"]]
        self.assertEqual(first_ids, ["e_start", "e_mid"])
        self.assertEqual(second_ids, ["e_boundary", "e_next_mid"])
        self.assertEqual(len(first_ids) + len(second_ids), 4)
        self.assertTrue(set(first_ids).isdisjoint(set(second_ids)))

    def test_future_event_and_completion_leak_blocked(self) -> None:
        """Future event_ts and future completion_ts are strictly blocked and never alter valid output."""
        cutoff = 1733300600.0
        base_events = [
            _make_event("e_valid_1", event_ts=1733300520.0, completion_ts=1733300590.0),
            _make_event("e_valid_2", event_ts=1733300560.0, completion_ts=None),
        ]
        leaking_events = [
            *base_events,
            _make_event("e_future_ts", event_ts=1733300605.0, completion_ts=1733300800.0, surge_ratio=5.5),
            _make_event("e_future_comp", event_ts=1733300550.0, completion_ts=1733300720.0, surge_ratio=4.9),
        ]
        res_clean = self.service.gate_stream(base_events, request_cutoff_ts=cutoff, persist_watermark=False)
        res_leaked = self.service.gate_stream(leaking_events, request_cutoff_ts=cutoff, persist_watermark=False)

        self.assertEqual([e.event_id for e in res_clean.valid_events], [e.event_id for e in res_leaked.valid_events])
        self.assertEqual(len(res_leaked.future_blocked_decisions), 2)
        reasons = {d.reason_code for d in res_leaked.future_blocked_decisions}
        self.assertEqual(reasons, {"FUTURE_TIMESTAMP_LEAK", "FUTURE_COMPLETION_LEAK"})

    def test_cutoff_exact_end_excluded_by_half_open_rule(self) -> None:
        """Event timestamp exactly equal to request_cutoff_ts is excluded from [cutoff-W, cutoff)."""
        cutoff = 1733300600.0
        events = [
            _make_event("e_exact_start", event_ts=1733300300.0),
            _make_event("e_exact_end", event_ts=1733300600.0),
        ]
        res = self.service.gate_stream(events, request_cutoff_ts=cutoff, window_sec=300.0)
        self.assertEqual([e.event_id for e in res.valid_events], ["e_exact_start"])
        self.assertEqual(len(res.out_of_window_decisions), 1)
        self.assertEqual(res.out_of_window_decisions[0].event.event_id, "e_exact_end")

    def test_late_event_beyond_persisted_watermark_grace(self) -> None:
        """Events older than persisted watermark - allowed_lateness_sec are routed as LATE_BEYOND_WATERMARK."""
        cutoff = 1733300600.0
        self.service.seed_watermarks({"zone_cbd_01": 1733300560.0}, allowed_lateness_sec=45.0)
        events = [
            _make_event("e_late_gps", event_ts=1733300500.0, event_type="gps_ping"),
            _make_event("e_late_beacon", event_ts=1733300510.0, event_type="order_beacon"),
            _make_event("e_within_grace", event_ts=1733300520.0, event_type="gps_ping"),
        ]
        res = self.service.gate_stream(events, request_cutoff_ts=cutoff, allowed_lateness_sec=45.0)
        self.assertEqual([e.event_id for e in res.valid_events], ["e_within_grace"])
        self.assertEqual(len(res.late_decisions), 2)
        self.assertEqual(
            {d.reason_code for d in res.late_decisions},
            {"LATE_GPS_PING", "EXPIRED_ORDER_BEACON"},
        )

    def test_watermark_persists_monotonically_in_sqlite_wal(self) -> None:
        """Watermark advances monotonically in SQLite WAL and never regresses or jumps on future leaks."""
        cutoff = 1733300600.0
        self.assertEqual(self.store.journal_mode(), "wal")
        self.service.gate_stream(
            [
                _make_event("e1", event_ts=1733300520.0),
                _make_event("e2", event_ts=1733300575.0),
                _make_event("e3_older", event_ts=1733300540.0),
                _make_event("e4_future", event_ts=1733300900.0),
            ],
            request_cutoff_ts=cutoff,
        )
        reopened = WatermarkWalStore(self.db_path)
        try:
            reader = TripWatermarkGateService(reopened)
            wm = reader.get_zone_watermark("zone_cbd_01")
            self.assertIsNotNone(wm)
            assert wm is not None
            self.assertEqual(wm.watermark_ts, 1733300575.0)
            self.assertEqual(wm.last_event_id, "e2")
        finally:
            reopened.close()

    def test_non_finite_telemetry_isolated_and_conservation_holds(self) -> None:
        """NaN/Inf telemetry is intercepted safely and event conservation remains exact."""
        cutoff = 1733300600.0
        bad = _make_event("e_nan", event_ts=1733300550.0, surge_ratio=float("nan"))
        good = _make_event("e_ok", event_ts=1733300560.0)
        res = self.service.gate_stream([bad, good], request_cutoff_ts=cutoff)
        self.assertTrue(res.conservation_holds())
        self.assertEqual(len(res.valid_events), 1)
        self.assertEqual(len(res.late_decisions), 1)
        self.assertEqual(res.late_decisions[0].disposition, GateDisposition.LATE_BEYOND_WATERMARK)
        self.assertEqual(res.late_decisions[0].reason_code, "INVALID_TELEMETRY")


if __name__ == "__main__":
    unittest.main()
