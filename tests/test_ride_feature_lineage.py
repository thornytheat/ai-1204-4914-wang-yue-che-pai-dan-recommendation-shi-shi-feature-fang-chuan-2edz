"""Unit tests for M7 ride_feature_lineage covering conservation, WAL persistence, atomic export, and version propagation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ride_eta_features.core.watermark_wal_db import WatermarkWalStore, project_root_dir
from ride_eta_features.ride_feature_lineage.service import RideFeatureLineageService


def _read_sample(name: str) -> dict:
    return json.loads((project_root_dir() / "sample_data" / name).read_text(encoding="utf-8"))


class TestRideFeatureLineage(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "lineage.sqlite3"
        self.export_dir = Path(self.tmpdir.name) / "exports"
        self.store = WatermarkWalStore(self.db_path)
        self.service = RideFeatureLineageService(self.store)
        self.priors = _read_sample("zone_historical_priors.json")
        self.versions = _read_sample("transform_versions.json")
        self.requests = _read_sample("dispatch_requests.json")["requests"]

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_normal_pipeline_exact_conservation_and_wal_persistence(self) -> None:
        """Normal stream satisfies ingested == valid + late + future + out_of_window and persists in SQLite WAL."""
        stream = _read_sample("trip_stream_normal.json")
        result = self.service.execute_pipeline(
            stream_payload=stream,
            priors_payload=self.priors,
            versions_payload=self.versions,
            requests_payload=self.requests,
            batch_id="lineage_normal",
            export_dir=self.export_dir,
        )
        cons = result.manifest.conservation
        self.assertTrue(cons.conservation_ok)
        self.assertEqual(cons.discrepancy, 0)
        self.assertEqual(cons.ingested_total, len(stream["events"]))
        self.assertEqual(cons.valid_encoded, len(stream["events"]))
        self.assertEqual(cons.quarantined_late, 0)
        self.assertEqual(cons.future_blocked, 0)
        self.assertTrue(result.manifest.batch_invariance_passed)

        persisted = self.service.get_run(result.manifest.run_id)
        self.assertIsNotNone(persisted)
        assert persisted is not None
        self.assertEqual(persisted["active_version_id"], "v2.0-welford-eta")

    def test_degraded_pipeline_conservation_and_quarantine_balance(self) -> None:
        """Degraded stream with late pings, future leaks, boundary end, and OOD maintains exact conservation."""
        stream = _read_sample("trip_stream_degraded.json")
        result = self.service.execute_pipeline(
            stream_payload=stream,
            priors_payload=self.priors,
            versions_payload=self.versions,
            requests_payload=self.requests,
            batch_id="lineage_degraded",
        )
        cons = result.manifest.conservation
        self.assertTrue(cons.conservation_ok)
        self.assertEqual(cons.discrepancy, 0)
        self.assertGreaterEqual(cons.quarantined_late, 2)
        self.assertEqual(cons.future_blocked, 2)
        self.assertEqual(cons.out_of_window, 1)
        self.assertEqual(
            cons.ingested_total,
            cons.valid_encoded + cons.quarantined_late + cons.future_blocked + cons.out_of_window,
        )
        self.assertGreaterEqual(result.manifest.ood_rejected_count, 1)
        self.assertGreaterEqual(result.manifest.backfilled_zone_count, 2)

    def test_atomic_json_export_roundtrip_integrity(self) -> None:
        """Exported lineage JSON is written atomically without leftover temp files and matches SQLite state."""
        stream = _read_sample("trip_stream_normal.json")
        result = self.service.execute_pipeline(
            stream_payload=stream,
            priors_payload=self.priors,
            versions_payload=self.versions,
            requests_payload=self.requests,
            batch_id="lineage_export",
            export_dir=self.export_dir,
        )
        self.assertIsNotNone(result.manifest.export_path)
        assert result.manifest.export_path is not None
        export_file = Path(result.manifest.export_path)
        self.assertTrue(export_file.is_file())
        tmp_files = [p for p in self.export_dir.iterdir() if p.name.startswith(".tmp_")]
        self.assertEqual(tmp_files, [])

        disk_payload = json.loads(export_file.read_text(encoding="utf-8"))
        self.assertEqual(disk_payload["run_id"], result.manifest.run_id)
        self.assertEqual(disk_payload["batch_checksum"], result.manifest.batch_checksum)

        second_target = self.export_dir / "manual_copy.json"
        self.service.export_run(result.manifest.run_id, second_target)
        self.assertEqual(
            json.loads(second_target.read_text(encoding="utf-8"))["config_fingerprint"],
            result.manifest.config_fingerprint,
        )

    def test_cross_module_version_param_mutation_propagates_cache_invalidation(self) -> None:
        """Updating transform params propagates new config_fingerprint through encoder cache invalidation and lineage."""
        stream = _read_sample("trip_stream_normal.json")
        run1 = self.service.execute_pipeline(
            stream_payload=stream,
            priors_payload=self.priors,
            versions_payload=self.versions,
            requests_payload=self.requests,
            batch_id="prop_run1",
        )
        # Re-run with same version -> cache hits.
        run2 = self.service.execute_pipeline(
            stream_payload=stream,
            priors_payload=self.priors,
            versions_payload=None,
            requests_payload=self.requests,
            batch_id="prop_run2",
        )
        self.assertGreater(run2.manifest.cache_hits, 0)
        self.assertEqual(run2.manifest.config_fingerprint, run1.manifest.config_fingerprint)

        # Mutate active version parameters via M3 router -> M4 must recompute with new fingerprint.
        updated = self.service.version_router.update_params(
            "v2.0-welford-eta",
            {"window_sec": 300, "variance_eps": 1e-6, "clip_zscore": 4.0, "surge_power": 1.35},
        )
        self.assertGreater(updated.invalidated_cache_rows, 0)
        run3 = self.service.execute_pipeline(
            stream_payload=stream,
            priors_payload=self.priors,
            versions_payload=None,
            requests_payload=self.requests,
            batch_id="prop_run3",
        )
        self.assertNotEqual(run3.manifest.config_fingerprint, run1.manifest.config_fingerprint)
        self.assertEqual(run3.manifest.cache_hits, 0)
        self.assertNotEqual(run3.manifest.batch_checksum, run1.manifest.batch_checksum)

    def test_list_runs_returns_persisted_history(self) -> None:
        """Persisted runs can be listed across re-opened SQLite WAL connections."""
        stream_n = _read_sample("trip_stream_normal.json")
        stream_d = _read_sample("trip_stream_degraded.json")
        self.service.execute_pipeline(stream_n, self.priors, self.versions, self.requests, batch_id="b1")
        self.service.execute_pipeline(stream_d, self.priors, self.versions, self.requests, batch_id="b2")

        reopened = WatermarkWalStore(self.db_path)
        try:
            reader = RideFeatureLineageService(reopened)
            runs = reader.list_runs(limit=10)
            self.assertEqual(len(runs), 2)
        finally:
            reopened.close()

    def test_export_missing_run_raises_key_error(self) -> None:
        """Exporting a non-existent run_id fails explicitly with KeyError."""
        with self.assertRaises(KeyError):
            self.service.export_run("run_does_not_exist", self.export_dir / "none.json")


if __name__ == "__main__":
    unittest.main()
