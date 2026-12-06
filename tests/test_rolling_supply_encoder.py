"""Unit tests for M4 rolling_supply_encoder covering  Welford variance stability and  cache invalidation."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from ride_eta_features.core.watermark_wal_db import WatermarkWalStore
from ride_eta_features.rolling_supply_encoder.contracts import (
    CacheLookupStatus,
    ZoneFreshnessStatus,
)
from ride_eta_features.rolling_supply_encoder.service import RollingSupplyEncoderService
from ride_eta_features.transform_ver_router.contracts import TransformVersionSpec
from ride_eta_features.transform_ver_router.service import TransformVersionRouterService
from ride_eta_features.trip_watermark_gate.contracts import TripTelemetryEvent, WindowSpec


def _make_zone_event(
    event_id: str,
    zone_id: str,
    event_ts: float,
    surge: float,
    wait_sec: float = 50.0,
    eta_sec: float = 200.0,
    gap: float = -0.1,
    speed: float = 25.0,
) -> TripTelemetryEvent:
    return TripTelemetryEvent(
        event_id=event_id,
        driver_id="drv_401",
        order_id="ord_401",
        zone_id=zone_id,
        district_id="dist_chaoyang",
        event_type="gps_ping",
        event_ts=event_ts,
        ingest_ts=event_ts + 1.0,
        completion_ts=None,
        surge_ratio=surge,
        driver_wait_sec=wait_sec,
        pickup_eta_sec=eta_sec,
        supply_demand_gap=gap,
        cruising_speed_kmh=speed,
    )


class TestRollingSupplyEncoder(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "encoder.sqlite3"
        self.store = WatermarkWalStore(self.db_path)
        self.router = TransformVersionRouterService(self.store)
        self.encoder = RollingSupplyEncoderService(self.store, default_eps=1e-6)
        self.window = WindowSpec(window_start=1733300300.0, window_end=1733300600.0)
        self.version = self.router.register_version(
            TransformVersionSpec(
                version_id="v2.0",
                family="dispatch_supply_eta",
                code_version="2.0.1",
                effective_from=1733300000.0,
                effective_to=1733310000.0,
                params={"variance_eps": 1e-6, "clip_zscore": 5.0, "surge_power": 1.0},
            )
        ).version

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_welford_huge_offset_prevents_catastrophic_cancellation(self) -> None:
        """Mean ~1e5 with 1e-4 perturbations preserves exact variance without cancellation or NaN."""
        vals = [100000.0001, 100000.0002, 100000.0003]
        stats = self.encoder.compute_scalar_welford(vals, eps=1e-12)
        expected_var = ((1e-4) ** 2 + 0.0 + (1e-4) ** 2) / 3.0
        self.assertGreaterEqual(stats.variance, 0.0)
        self.assertAlmostEqual(stats.mean, 100000.0002, places=7)
        self.assertAlmostEqual(stats.variance, expected_var, places=14)
        self.assertTrue(math.isfinite(stats.std_eps))

    def test_zero_variance_constant_feature_safe_output_and_finite_sensitivity(self) -> None:
        """Constant feature column does not divide by zero and yields finite sensitivity."""
        matrix = [
            [100000.0001, 50.0, 200.0, -0.1, 25.0],
            [100000.0002, 50.0, 200.0, -0.1, 25.0],
            [100000.0003, 50.0, 200.0, -0.1, 25.0],
        ]
        stats_list, norm_latest, sensitivities = self.encoder.normalize_matrix(matrix, eps=1e-6)
        for col in range(1, 5):
            self.assertEqual(stats_list[col].variance, 0.0)
            self.assertEqual(norm_latest[col], 0.0)
            self.assertTrue(math.isfinite(sensitivities[col]))
        self.assertTrue(all(math.isfinite(v) for v in norm_latest))
        self.assertTrue(all(math.isfinite(g) for g in sensitivities))

    def test_cache_hit_and_invalidation_on_version_fingerprint_change(self) -> None:
        """Cached rolling aggregates hit on identical fingerprint and invalidate upon param change."""
        events = [
            _make_zone_event("e1", "zone_cbd_01", 1733300510.0, surge=1.3),
            _make_zone_event("e2", "zone_cbd_01", 1733300540.0, surge=1.4),
            _make_zone_event("e3", "zone_cbd_01", 1733300575.0, surge=1.5),
        ]
        first = self.encoder.encode_zone_events(
            "zone_cbd_01", "dist_chaoyang", events, self.window, self.version, use_cache=True
        )
        second = self.encoder.encode_zone_events(
            "zone_cbd_01", "dist_chaoyang", events, self.window, self.version, use_cache=True
        )
        self.assertEqual(first.cache_status, CacheLookupStatus.CACHE_MISS_COMPUTED)
        self.assertEqual(second.cache_status, CacheLookupStatus.CACHE_HIT)
        self.assertEqual(first.raw_means, second.raw_means)

        # Mutate transform version parameter (changing surge_power and config_fingerprint).
        v_changed = TransformVersionSpec(
            version_id="v2.0",
            family="dispatch_supply_eta",
            code_version="2.0.1",
            effective_from=1733300000.0,
            effective_to=1733310000.0,
            params={"variance_eps": 1e-6, "clip_zscore": 5.0, "surge_power": 1.4},
            config_fingerprint="changed_fingerprint_hash_v2",
        )
        third = self.encoder.encode_zone_events(
            "zone_cbd_01", "dist_chaoyang", events, self.window, v_changed, use_cache=True
        )
        self.assertEqual(third.cache_status, CacheLookupStatus.CACHE_INVALIDATED_VERSION_CHANGE)
        self.assertGreater(third.raw_means[0], first.raw_means[0])

    def test_freshness_status_fresh_sparse_and_timed_out(self) -> None:
        """Zones classify cleanly into FRESH, SPARSE_DEGRADED, and TIMED_OUT_EMPTY."""
        fresh_events = [
            _make_zone_event("f1", "zone_fresh", 1733300520.0, 1.2),
            _make_zone_event("f2", "zone_fresh", 1733300550.0, 1.3),
            _make_zone_event("f3", "zone_fresh", 1733300580.0, 1.4),
        ]
        sparse_events = [_make_zone_event("s1", "zone_sparse", 1733300575.0, 1.2)]
        stale_events = [
            _make_zone_event("t1", "zone_stale", 1733300310.0, 1.2),
            _make_zone_event("t2", "zone_stale", 1733300320.0, 1.3),
            _make_zone_event("t3", "zone_stale", 1733300330.0, 1.4),
        ]
        snap_fresh = self.encoder.encode_zone_events("zone_fresh", "d1", fresh_events, self.window, self.version)
        snap_sparse = self.encoder.encode_zone_events("zone_sparse", "d1", sparse_events, self.window, self.version)
        snap_stale = self.encoder.encode_zone_events("zone_stale", "d1", stale_events, self.window, self.version)
        snap_empty = self.encoder.encode_zone_events("zone_empty", "d1", [], self.window, self.version)

        self.assertEqual(snap_fresh.freshness_status, ZoneFreshnessStatus.FRESH)
        self.assertEqual(snap_sparse.freshness_status, ZoneFreshnessStatus.SPARSE_DEGRADED)
        self.assertEqual(snap_stale.freshness_status, ZoneFreshnessStatus.SPARSE_DEGRADED)
        self.assertEqual(snap_empty.freshness_status, ZoneFreshnessStatus.TIMED_OUT_EMPTY)

    def test_event_ordering_determinism(self) -> None:
        """Shuffling input event order produces identical Welford means, variances, and latest normalized vector."""
        e1 = _make_zone_event("e1", "zone_order", 1733300510.0, 1.15)
        e2 = _make_zone_event("e2", "zone_order", 1733300540.0, 1.35)
        e3 = _make_zone_event("e3", "zone_order", 1733300580.0, 1.55)
        snap_a = self.encoder.encode_zone_events("zone_order", "d1", [e1, e2, e3], self.window, self.version, use_cache=False)
        snap_b = self.encoder.encode_zone_events("zone_order", "d1", [e3, e1, e2], self.window, self.version, use_cache=False)
        self.assertEqual(snap_a.raw_means, snap_b.raw_means)
        self.assertEqual(snap_a.raw_variances, snap_b.raw_variances)
        self.assertEqual(snap_a.normalized_latest, snap_b.normalized_latest)

    def test_non_positive_eps_rejected(self) -> None:
        """Non-positive variance eps raises ValueError."""
        with self.assertRaises(ValueError):
            self.encoder.compute_scalar_welford([1.0, 2.0], eps=0.0)


if __name__ == "__main__":
    unittest.main()
