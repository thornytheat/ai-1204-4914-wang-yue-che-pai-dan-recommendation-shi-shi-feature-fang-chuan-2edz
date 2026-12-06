"""SQLite WAL lineage ledger persistence, conservation auditor, and atomic JSON manifest exporter."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from ride_eta_features.core.watermark_wal_db import (
    WatermarkWalStore,
    atomic_write_json,
    canonical_digest,
)
from ride_eta_features.delayed_ping_isolator.contracts import IsolatorBatchReport
from ride_eta_features.dispatch_batch_packer.contracts import (
    BatchInvarianceAudit,
    DispatchFeatureBatch,
)
from ride_eta_features.ride_feature_lineage.contracts import (
    ConservationCheck,
    LineageRunManifest,
)
from ride_eta_features.rolling_supply_encoder.contracts import ZoneEncodingBatchResult
from ride_eta_features.transform_ver_router.contracts import TransformVersionSpec
from ride_eta_features.trip_watermark_gate.contracts import WatermarkGateBatchResult
from ride_eta_features.zone_prior_backfill.contracts import BackfillBatchResult


class LineageLedgerEngine:
    """Verifies cross-module conservation invariants and persists atomic lineage manifests."""

    def __init__(self, store: WatermarkWalStore) -> None:
        self._store = store

    @staticmethod
    def verify_conservation(
        gate_result: WatermarkGateBatchResult,
        isolator_report: IsolatorBatchReport,
        encoding_result: ZoneEncodingBatchResult,
    ) -> ConservationCheck:
        """Verify ingested_total == valid_encoded + quarantined_late + future_blocked + out_of_window."""
        ingested = gate_result.ingested_total
        valid_encoded = encoding_result.total_valid_events_encoded
        late_cnt = len(gate_result.late_decisions)
        future_cnt = len(gate_result.future_blocked_decisions)
        out_cnt = len(gate_result.out_of_window_decisions)
        persisted_quarantined = len(isolator_report.quarantined_records)

        accounted = valid_encoded + late_cnt + future_cnt + out_cnt
        discrepancy = ingested - accounted
        expected_rejected = late_cnt + future_cnt + out_cnt
        ok = (
            discrepancy == 0
            and valid_encoded == len(gate_result.valid_events)
            and persisted_quarantined == expected_rejected
            and gate_result.conservation_holds()
        )
        return ConservationCheck(
            ingested_total=ingested,
            valid_encoded=valid_encoded,
            quarantined_late=late_cnt,
            future_blocked=future_cnt,
            out_of_window=out_cnt,
            quarantined_persisted=persisted_quarantined,
            conservation_ok=ok,
            discrepancy=discrepancy,
        )

    def build_and_persist_manifest(
        self,
        stream_id: str,
        active_version: TransformVersionSpec,
        gate_result: WatermarkGateBatchResult,
        isolator_report: IsolatorBatchReport,
        encoding_result: ZoneEncodingBatchResult,
        backfill_result: BackfillBatchResult,
        packed_batch: DispatchFeatureBatch,
        invariance_audit: BatchInvarianceAudit,
        export_dir: str | Path | None = None,
    ) -> LineageRunManifest:
        """Build full lineage manifest, store in SQLite WAL, and optionally export atomically to JSON."""
        conservation = self.verify_conservation(gate_result, isolator_report, encoding_result)
        now_ts = self._store.now_ts()
        run_digest = canonical_digest(
            {
                "stream_id": stream_id,
                "cutoff": gate_result.request_cutoff_ts,
                "version_id": active_version.version_id,
                "config_fingerprint": active_version.config_fingerprint,
                "batch_checksum": packed_batch.batch_checksum,
                "ingested": conservation.ingested_total,
            }
        )
        run_id = f"run_{run_digest[:14]}"

        manifest = LineageRunManifest(
            run_id=run_id,
            stream_id=stream_id,
            request_cutoff_ts=gate_result.request_cutoff_ts,
            active_version_id=active_version.version_id,
            config_fingerprint=active_version.config_fingerprint,
            conservation=conservation,
            zone_watermarks=dict(gate_result.zone_watermarks),
            quarantine_reason_counts=dict(isolator_report.reason_counts),
            empty_positive_bucket_count=isolator_report.empty_positive_bucket_count,
            cache_hits=encoding_result.cache_hits,
            cache_misses=encoding_result.cache_misses,
            cache_invalidations=encoding_result.cache_invalidations,
            live_zone_count=backfill_result.live_zone_count,
            backfilled_zone_count=backfill_result.backfilled_zone_count,
            ood_rejected_count=backfill_result.ood_rejected_count,
            batch_id=packed_batch.batch_id,
            batch_size=packed_batch.batch_size,
            batch_checksum=packed_batch.batch_checksum,
            batch_invariance_passed=invariance_audit.passed,
            max_batch_invariance_diff=max(
                invariance_audit.max_vector_abs_diff,
                invariance_audit.max_score_abs_diff,
            ),
            export_path=None,
            created_at=now_ts,
        )

        if export_dir is not None:
            target = Path(export_dir) / f"{run_id}.json"
            manifest = replace(manifest, export_path=str(target))
            atomic_write_json(target, manifest.to_dict())

        with self._store.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO lineage_runs (
                    run_id, stream_id, request_cutoff_ts, active_version_id, config_fingerprint,
                    ingested_total, valid_encoded, quarantined_late, future_blocked,
                    out_of_window, conservation_ok, manifest_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest.run_id,
                    manifest.stream_id,
                    manifest.request_cutoff_ts,
                    manifest.active_version_id,
                    manifest.config_fingerprint,
                    conservation.ingested_total,
                    conservation.valid_encoded,
                    conservation.quarantined_late,
                    conservation.future_blocked,
                    conservation.out_of_window,
                    1 if conservation.conservation_ok else 0,
                    json.dumps(manifest.to_dict(), sort_keys=True, ensure_ascii=False),
                    now_ts,
                ),
            )
        return manifest

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._store.connection() as conn:
            row = conn.execute(
                "SELECT manifest_json FROM lineage_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(str(row["manifest_json"]))

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._store.connection() as conn:
            rows = conn.execute(
                """
                SELECT manifest_json
                FROM lineage_runs
                ORDER BY created_at DESC, run_id ASC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [json.loads(str(r["manifest_json"])) for r in rows]

    def export_run_atomic(self, run_id: str, output_path: str | Path) -> Path:
        """Export a persisted lineage run manifest atomically to JSON."""
        manifest = self.get_run(run_id)
        if manifest is None:
            raise KeyError(f"Lineage run not found: {run_id}")
        return atomic_write_json(output_path, manifest)
