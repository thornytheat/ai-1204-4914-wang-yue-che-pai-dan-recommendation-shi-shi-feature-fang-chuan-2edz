"""Unit tests for M3 transform_ver_router covering  window overlap and  DAG/fingerprint invalidation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ride_eta_features.core.watermark_wal_db import WatermarkWalStore
from ride_eta_features.transform_ver_router.contracts import (
    DagCycleError,
    TransformVersionSpec,
    VersionConflictError,
)
from ride_eta_features.transform_ver_router.service import TransformVersionRouterService


class TestTransformVersionRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "versions.sqlite3"
        self.store = WatermarkWalStore(self.db_path)
        self.router = TransformVersionRouterService(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_overlapping_effective_windows_blocked(self) -> None:
        """Overlapping effective windows [from, to) in the same family are blocked and reported."""
        v1 = TransformVersionSpec(
            version_id="v1.0",
            family="dispatch_supply_eta",
            code_version="1.0.0",
            effective_from=1000.0,
            effective_to=2000.0,
            params={"window_sec": 300},
        )
        v_overlap = TransformVersionSpec(
            version_id="v1.1-overlap",
            family="dispatch_supply_eta",
            code_version="1.1.0",
            effective_from=1500.0,
            effective_to=2500.0,
            params={"window_sec": 300},
        )
        res1 = self.router.register_version(v1)
        res2 = self.router.register_version(v_overlap, reject_overlap=True)
        self.assertTrue(res1.accepted)
        self.assertFalse(res2.accepted)
        self.assertEqual(res2.status, "CONFLICT_BLOCKED")
        self.assertEqual(res2.conflicting_version_ids, ("v1.0",))
        with self.assertRaises(VersionConflictError):
            self.router.register_version(v_overlap, reject_overlap=True, raise_on_conflict=True)

    def test_adjacent_half_open_versions_allowed_and_routed_uniquely(self) -> None:
        """Adjacent [1000, 2000) and [2000, 3000) versions do not overlap and resolve cleanly at boundary 2000."""
        self.router.register_version(
            TransformVersionSpec("v1", "dispatch_supply_eta", "1.0", 1000.0, 2000.0, {"surge_power": 1.0})
        )
        res_v2 = self.router.register_version(
            TransformVersionSpec("v2", "dispatch_supply_eta", "2.0", 2000.0, 3000.0, {"surge_power": 1.2})
        )
        self.assertTrue(res_v2.accepted)
        at_before = self.router.resolve_active(1999.9)
        at_boundary = self.router.resolve_active(2000.0)
        at_after_end = self.router.resolve_active(3000.0)
        self.assertIsNotNone(at_before)
        self.assertIsNotNone(at_boundary)
        assert at_before is not None and at_boundary is not None
        self.assertEqual(at_before.version_id, "v1")
        self.assertEqual(at_boundary.version_id, "v2")
        self.assertIsNone(at_after_end)

    def test_dag_cycle_detection_and_topological_order(self) -> None:
        """Cyclic feature transform dependency graph is detected with explicit cycle path."""
        valid_dag = {
            "raw_gps": [],
            "rolling_welford": ["raw_gps"],
            "prior_backfill": ["rolling_welford"],
            "batch_pack": ["prior_backfill"],
        }
        ok_res = self.router.validate_transform_dag(valid_dag)
        self.assertTrue(ok_res.is_acyclic)
        self.assertEqual(ok_res.topological_order[0], "raw_gps")
        self.assertEqual(ok_res.topological_order[-1], "batch_pack")

        cyclic_dag = {
            "node_a": ["node_c"],
            "node_b": ["node_a"],
            "node_c": ["node_b"],
        }
        bad_res = self.router.validate_transform_dag(cyclic_dag, raise_on_cycle=False)
        self.assertFalse(bad_res.is_acyclic)
        self.assertGreaterEqual(len(bad_res.cycle_path), 4)
        with self.assertRaises(DagCycleError):
            self.router.validate_transform_dag(cyclic_dag, raise_on_cycle=True)

    def test_param_update_changes_fingerprint_and_evicts_stale_cache(self) -> None:
        """Modifying version parameters changes config_fingerprint and purges stale cache metadata."""
        reg = self.router.register_version(
            TransformVersionSpec(
                version_id="v2.0",
                family="dispatch_supply_eta",
                code_version="2.0.1",
                effective_from=1000.0,
                effective_to=5000.0,
                params={"clip_zscore": 4.5, "surge_power": 1.15},
            )
        )
        old_fp = reg.version.config_fingerprint
        # Seed a cached zone entry bound to old_fp.
        with self.store.connection() as conn:
            conn.execute(
                """
                INSERT INTO feature_cache_meta (
                    cache_key, zone_id, version_id, config_fingerprint,
                    window_start, window_end, valid_event_count, stats_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("zone_cbd:1000:1300", "zone_cbd", "v2.0", old_fp, 1000.0, 1300.0, 3, "{}", 1.0),
            )
        self.assertEqual(self.store.table_counts()["feature_cache_meta"], 1)

        updated = self.router.update_params("v2.0", {"clip_zscore": 3.5, "surge_power": 1.25})
        self.assertTrue(updated.accepted)
        self.assertNotEqual(updated.version.config_fingerprint, old_fp)
        self.assertEqual(updated.invalidated_cache_rows, 1)
        self.assertEqual(self.store.table_counts()["feature_cache_meta"], 0)

    def test_register_catalog_propagates_dag_digest_into_fingerprint(self) -> None:
        """Changing upstream DAG topology changes downstream version config_fingerprint."""
        v_raw = {
            "version_id": "v_dag_1",
            "family": "dispatch_supply_eta",
            "code_version": "2.0.0",
            "effective_from": 1000.0,
            "effective_to": 2000.0,
            "upstream_nodes": ["raw_gps_gate"],
            "params": {"window_sec": 300},
        }
        cat1 = self.router.register_catalog([v_raw], dag_edges={"raw_gps_gate": []})
        fp1 = cat1["outcomes"][0]["version"]["config_fingerprint"]
        cat2 = self.router.register_catalog(
            [v_raw],
            dag_edges={"raw_gps_gate": [], "extra_filter": ["raw_gps_gate"]},
        )
        fp2 = cat2["outcomes"][0]["version"]["config_fingerprint"]
        self.assertNotEqual(fp1, fp2)

    def test_invalid_interval_rejected(self) -> None:
        """Half-open interval with effective_to <= effective_from raises ValueError."""
        with self.assertRaises(ValueError):
            TransformVersionSpec("v_bad", "dispatch_supply_eta", "1.0", 2000.0, 2000.0)


if __name__ == "__main__":
    unittest.main()
