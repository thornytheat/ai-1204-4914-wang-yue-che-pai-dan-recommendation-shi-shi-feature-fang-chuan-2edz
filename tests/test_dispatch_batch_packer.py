"""Unit tests for M6 dispatch_batch_packer covering  strict batch=1 vs dynamic padded batch invariance."""

from __future__ import annotations

import json
import math
import unittest

from ride_eta_features.core.watermark_wal_db import project_root_dir
from ride_eta_features.dispatch_batch_packer.contracts import DispatchFeatureRequest
from ride_eta_features.dispatch_batch_packer.service import DispatchBatchPackerService
from ride_eta_features.zone_prior_backfill.contracts import BackfillTier, ResolvedZoneFeature


def _build_resolved_zones() -> dict[str, ResolvedZoneFeature]:
    specs = {
        "zone_cbd_01": ((1.42, 48.0, 212.0, -0.26, 22.5), (1.40, 50.0, 215.0, -0.25, 22.0), (0.18, 12.0, 38.0, 0.14, 4.5), BackfillTier.LIVE_FRESH, False),
        "zone_techpark_n3": ((1.22, 61.0, 180.0, 0.04, 30.0), (1.20, 62.0, 180.0, 0.05, 30.0), (0.15, 14.0, 32.0, 0.12, 5.2), BackfillTier.LIVE_FRESH, False),
        "zone_station_south": ((1.67, 32.0, 273.0, -0.48, 17.9), (1.65, 34.0, 270.0, -0.46, 18.5), (0.22, 10.0, 44.0, 0.16, 4.0), BackfillTier.LIVE_FRESH, False),
        "zone_airport_t2": ((1.33, 104.0, 300.0, 0.12, 46.5), (1.32, 104.0, 300.0, 0.12, 46.0), (0.16, 22.0, 52.0, 0.15, 7.5), BackfillTier.LIVE_FRESH, False),
        "zone_suburb_west": ((1.08, 88.0, 240.0, 0.18, 36.0), (1.08, 88.0, 240.0, 0.18, 36.0), (0.12, 18.0, 45.0, 0.15, 6.0), BackfillTier.ZONE_TIMESLOT_PRIOR, False),
        "zone_empty_dock": ((1.25, 68.0, 230.0, -0.05, 28.0), (1.25, 68.0, 230.0, -0.05, 28.0), (0.25, 20.0, 55.0, 0.22, 7.0), BackfillTier.CITY_GLOBAL_PRIOR, False),
        "zone_ood_tunnel": ((1.28, 96.0, 288.0, 0.10, 42.0), (1.28, 96.0, 288.0, 0.10, 42.0), (0.19, 24.0, 56.0, 0.18, 8.0), BackfillTier.OOD_REJECTED_FALLBACK, True),
    }
    out: dict[str, ResolvedZoneFeature] = {}
    for zid, (vec, means, stds, tier, ood) in specs.items():
        out[zid] = ResolvedZoneFeature(
            zone_id=zid,
            district_id="dist_test",
            version_id="v2.0-welford-eta",
            config_fingerprint="fp_test_v2",
            tier=tier,
            prior_source_key="test",
            feature_vector=vec,
            reference_means=means,
            reference_stds=stds,
            raw_confidence=0.85,
            calibrated_confidence=0.25 if ood else 0.78,
            ood_distance=12.0 if ood else 0.4,
            ood_rejected=ood,
            ood_reason="OOD_REJECTED" if ood else "IN_DISTRIBUTION",
            valid_event_count=0 if tier is BackfillTier.CITY_GLOBAL_PRIOR else 3,
        )
    return out


class TestDispatchBatchPacker(unittest.TestCase):
    def setUp(self) -> None:
        self.packer = DispatchBatchPackerService()
        self.zones = _build_resolved_zones()
        req_doc = json.loads((project_root_dir() / "sample_data" / "dispatch_requests.json").read_text(encoding="utf-8"))
        self.sample_requests = req_doc["requests"]

    def test_batch1_vs_mixed_length_padded_batch6_invariance(self) -> None:
        """Packing each request individually (batch=1) equals mixed-length padded batch=6 within <1e-6."""
        audit = self.packer.verify_invariance("inv_test", self.sample_requests, self.zones)
        self.assertEqual(audit.batch_size, 6)
        self.assertEqual(audit.padded_seq_len, 6)
        self.assertTrue(audit.passed)
        self.assertLessEqual(audit.max_vector_abs_diff, 1e-9)
        self.assertLessEqual(audit.max_score_abs_diff, 1e-9)

    def test_explicit_extra_padding_does_not_alter_features_or_scores(self) -> None:
        """Appending arbitrary extra padding steps leaves fused vector and dispatch score identical."""
        req = self.sample_requests[2]  # seq_len == 1
        b_len1 = self.packer.pack_requests("pad1", [req], self.zones, explicit_padded_len=1)
        b_len12 = self.packer.pack_requests("pad12", [req], self.zones, explicit_padded_len=12)
        item1 = b_len1.items[0]
        item12 = b_len12.items[0]
        self.assertEqual(item1.padded_len, 1)
        self.assertEqual(item12.padded_len, 12)
        self.assertEqual(sum(item12.valid_mask), 1)
        self.assertEqual(item1.fused_feature_vector, item12.fused_feature_vector)
        self.assertEqual(item1.dispatch_score, item12.dispatch_score)

    def test_reordering_requests_preserves_per_request_output(self) -> None:
        """Shuffling peer requests inside a batch never changes any request's packed features or score."""
        forward = self.packer.pack_requests("fwd", self.sample_requests, self.zones)
        reversed_batch = self.packer.pack_requests("rev", list(reversed(self.sample_requests)), self.zones)
        fwd_map = {item.request_id: item for item in forward.items}
        rev_map = {item.request_id: item for item in reversed_batch.items}
        for req_id, f_item in fwd_map.items():
            self.assertEqual(f_item.fused_feature_vector, rev_map[req_id].fused_feature_vector)
            self.assertEqual(f_item.dispatch_score, rev_map[req_id].dispatch_score)

    def test_empty_trajectory_steps_handled_without_nan(self) -> None:
        """A dispatch request with zero trajectory steps produces zero pooled vector and finite score."""
        empty_req = DispatchFeatureRequest(
            request_id="disp_zero_steps",
            driver_id="drv_zero",
            zone_id="zone_cbd_01",
            target_zone_id="zone_techpark_n3",
            route_detour_km=1.0,
            trajectory_steps=(),
        )
        batch = self.packer.pack_requests("zero_batch", [empty_req], self.zones)
        item = batch.items[0]
        self.assertEqual(item.seq_len, 0)
        self.assertEqual(item.pooled_trajectory, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertTrue(math.isfinite(item.dispatch_score))
        self.assertTrue(all(math.isfinite(v) for v in item.fused_feature_vector))

    def test_ood_rejected_zone_penalizes_dispatch_score(self) -> None:
        """An OOD-rejected zone sets ood_flag=1.0 and reduces dispatch suitability score."""
        normal_req = {
            "request_id": "r_norm",
            "driver_id": "d1",
            "zone_id": "zone_airport_t2",
            "target_zone_id": "zone_cbd_01",
            "route_detour_km": 1.5,
            "trajectory_steps": [[1.32, 104.0, 300.0, 0.12, 46.0]],
        }
        ood_req = {
            "request_id": "r_ood",
            "driver_id": "d2",
            "zone_id": "zone_ood_tunnel",
            "target_zone_id": "zone_cbd_01",
            "route_detour_km": 1.5,
            "trajectory_steps": [[1.28, 96.0, 288.0, 0.10, 42.0]],
        }
        batch = self.packer.pack_requests("ood_cmp", [normal_req, ood_req], self.zones)
        self.assertFalse(batch.items[0].ood_rejected)
        self.assertTrue(batch.items[1].ood_rejected)
        self.assertEqual(batch.items[1].fused_feature_vector[-1], 1.0)
        self.assertLess(batch.items[1].dispatch_score, batch.items[0].dispatch_score)

    def test_missing_zone_raises_key_error_and_empty_batch_safe(self) -> None:
        """Empty request list returns valid empty batch; unknown zone raises KeyError."""
        empty_batch = self.packer.pack_requests("empty", [], self.zones)
        self.assertEqual(empty_batch.batch_size, 0)
        self.assertEqual(empty_batch.padded_seq_len, 0)

        bad_req = {
            "request_id": "r_missing",
            "driver_id": "d3",
            "zone_id": "zone_not_found",
            "target_zone_id": "zone_cbd_01",
            "route_detour_km": 1.0,
            "trajectory_steps": [[1.0, 10.0, 100.0, 0.0, 20.0]],
        }
        with self.assertRaises(KeyError):
            self.packer.pack_requests("bad", [bad_req], self.zones)


if __name__ == "__main__":
    unittest.main()
