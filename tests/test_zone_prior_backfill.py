"""Unit tests for M5 zone_prior_backfill covering  temperature calibration, OOD rejection, and 3-tier fallback."""

from __future__ import annotations

import json
import unittest

from ride_eta_features.core.watermark_wal_db import project_root_dir
from ride_eta_features.rolling_supply_encoder.contracts import (
    CacheLookupStatus,
    ZoneFeatureSnapshot,
    ZoneFreshnessStatus,
)
from ride_eta_features.zone_prior_backfill.contracts import BackfillTier, PriorTable
from ride_eta_features.zone_prior_backfill.service import ZonePriorBackfillService


def _load_sample_priors() -> PriorTable:
    raw = json.loads((project_root_dir() / "sample_data" / "zone_historical_priors.json").read_text(encoding="utf-8"))
    return PriorTable.from_dict(raw)


def _make_snapshot(
    zone_id: str,
    district_id: str,
    freshness: ZoneFreshnessStatus,
    valid_count: int,
    raw_means: tuple[float, ...],
) -> ZoneFeatureSnapshot:
    return ZoneFeatureSnapshot(
        zone_id=zone_id,
        district_id=district_id,
        version_id="v2.0",
        config_fingerprint="fp_v2",
        window_start=1733300300.0,
        window_end=1733300600.0,
        valid_event_count=valid_count,
        latest_event_ts=1733300580.0 if valid_count > 0 else None,
        freshness_lag_sec=20.0 if valid_count > 0 else None,
        freshness_status=freshness,
        cache_status=CacheLookupStatus.CACHE_MISS_COMPUTED,
        raw_means=raw_means,
        raw_variances=(0.01, 4.0, 25.0, 0.01, 1.0),
        raw_stds=(0.1, 2.0, 5.0, 0.1, 1.0),
        normalized_latest=(0.0, 0.0, 0.0, 0.0, 0.0),
        normalized_sensitivity=(0.0, 0.0, 0.0, 0.0, 0.0),
    )


class TestZonePriorBackfill(unittest.TestCase):
    def setUp(self) -> None:
        self.priors = _load_sample_priors()
        self.service = ZonePriorBackfillService()

    def test_temperature_scaling_reduces_ece_and_nll(self) -> None:
        """Temperature calibration reduces Expected Calibration Error (ECE) and NLL on overconfident logits."""
        overconfident_pairs = [
            (4.5, 1),
            (4.2, 1),
            (3.9, 0),
            (3.6, 1),
            (3.4, 0),
            (3.1, 1),
            (2.8, 0),
            (-3.2, 0),
            (-3.8, 1),
            (-4.1, 0),
            (-4.4, 0),
            (2.5, 1),
        ]
        summary = self.service.calibrate_temperature(overconfident_pairs)
        self.assertGreater(summary.fitted_temperature, 1.0)
        self.assertLess(summary.calibrated_nll, summary.uncalibrated_nll)
        self.assertLess(summary.calibrated_ece, summary.uncalibrated_ece)

    def test_ood_extreme_road_condition_triggers_explicit_rejection(self) -> None:
        """Synthetic OOD tunnel speed/ETA/surge triggers ood_rejected=True and safe prior fallback."""
        ood_snap = _make_snapshot(
            zone_id="zone_ood_tunnel",
            district_id="dist_shunyi",
            freshness=ZoneFreshnessStatus.FRESH,
            valid_count=5,
            raw_means=(9.8, 840.0, 5400.0, -2.4, 265.0),
        )
        resolved = self.service.resolve_single_zone(ood_snap, self.priors)
        self.assertTrue(resolved.ood_rejected)
        self.assertEqual(resolved.tier, BackfillTier.OOD_REJECTED_FALLBACK)
        self.assertIn("OOD_", resolved.ood_reason)
        self.assertLess(resolved.calibrated_confidence, 0.5)
        self.assertEqual(resolved.prior_source_key, "district:dist_shunyi")
        self.assertEqual(resolved.feature_vector, self.priors.district_priors["dist_shunyi"].mean_tuple())

    def test_three_tier_hierarchical_backfill_zone_district_city(self) -> None:
        """Timed-out zones walk zone_timeslot -> district -> city_global prior hierarchy accurately."""
        snap_zone = _make_snapshot("zone_suburb_west", "dist_haidian", ZoneFreshnessStatus.TIMED_OUT_EMPTY, 0, (0, 0, 0, 0, 0))
        snap_dist = _make_snapshot("zone_unknown_haidian", "dist_haidian", ZoneFreshnessStatus.TIMED_OUT_EMPTY, 0, (0, 0, 0, 0, 0))
        snap_city = _make_snapshot("zone_empty_dock", "dist_tongzhou", ZoneFreshnessStatus.TIMED_OUT_EMPTY, 0, (0, 0, 0, 0, 0))

        res_zone = self.service.resolve_single_zone(snap_zone, self.priors)
        res_dist = self.service.resolve_single_zone(snap_dist, self.priors)
        res_city = self.service.resolve_single_zone(snap_city, self.priors)

        self.assertEqual(res_zone.tier, BackfillTier.ZONE_TIMESLOT_PRIOR)
        self.assertEqual(res_zone.prior_source_key, "zone:zone_suburb_west")
        self.assertEqual(res_dist.tier, BackfillTier.DISTRICT_PRIOR)
        self.assertEqual(res_dist.prior_source_key, "district:dist_haidian")
        self.assertEqual(res_city.tier, BackfillTier.CITY_GLOBAL_PRIOR)
        self.assertEqual(res_city.prior_source_key, "city:global")

    def test_live_fresh_in_distribution_zone_preserved(self) -> None:
        """In-distribution FRESH zone passes OOD screening and retains live rolling mean."""
        live_means = (1.42, 48.0, 212.0, -0.26, 22.8)
        snap = _make_snapshot("zone_cbd_01", "dist_chaoyang", ZoneFreshnessStatus.FRESH, 4, live_means)
        resolved = self.service.resolve_single_zone(snap, self.priors)
        self.assertEqual(resolved.tier, BackfillTier.LIVE_FRESH)
        self.assertFalse(resolved.ood_rejected)
        self.assertEqual(resolved.feature_vector, live_means)
        self.assertGreaterEqual(resolved.calibrated_confidence, 0.55)

    def test_sparse_zone_shrinks_toward_historical_prior(self) -> None:
        """SPARSE_DEGRADED zone blends live signal with historical prior via shrinkage weight."""
        live_means = (1.60, 40.0, 240.0, -0.35, 20.0)
        snap = _make_snapshot("zone_cbd_01", "dist_chaoyang", ZoneFreshnessStatus.SPARSE_DEGRADED, 1, live_means)
        resolved = self.service.resolve_single_zone(snap, self.priors)
        self.assertEqual(resolved.tier, BackfillTier.BLENDED_SPARSE_ZONE)
        prior_surge = self.priors.zone_priors["zone_cbd_01"].surge_ratio
        self.assertGreater(resolved.feature_vector[0], prior_surge)
        self.assertLess(resolved.feature_vector[0], live_means[0])

    def test_standalone_ood_screening_endpoint_logic(self) -> None:
        """Standalone OOD screening catches subtle Mahalanobis outlier even within physical bounds."""
        normal = self.service.screen_ood([1.38, 51.0, 218.0, -0.24, 22.5], "zone_cbd_01", "dist_chaoyang", self.priors)
        extreme = self.service.screen_ood([5.5, 290.0, 900.0, -1.9, 95.0], "zone_cbd_01", "dist_chaoyang", self.priors)
        self.assertFalse(normal["ood_rejected"])
        self.assertTrue(extreme["ood_rejected"])
        self.assertGreater(extreme["ood_distance"], 4.5)


if __name__ == "__main__":
    unittest.main()
