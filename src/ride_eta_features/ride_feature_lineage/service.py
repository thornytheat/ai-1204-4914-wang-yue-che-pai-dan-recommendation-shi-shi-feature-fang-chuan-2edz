"""Public facade service orchestrating cross-module lineage verification and end-to-end feature execution."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from ride_eta_features.core.watermark_wal_db import WatermarkWalStore, load_policy
from ride_eta_features.delayed_ping_isolator.service import DelayedPingIsolatorService
from ride_eta_features.dispatch_batch_packer.service import DispatchBatchPackerService
from ride_eta_features.dispatch_roster_arbiter.contracts import (
    BatchSubmissionResult,
    BatchTransitionResult,
    BatchView,
    PublishedRoster,
    RosterPlan,
    RosterPublishResult,
)
from ride_eta_features.dispatch_roster_arbiter.service import DispatchRosterArbiterService
from ride_eta_features.ride_feature_lineage.contracts import (
    LineageRunManifest,
    PipelineExecutionResult,
)
from ride_eta_features.ride_feature_lineage.lineage_ledger import LineageLedgerEngine
from ride_eta_features.rolling_supply_encoder.service import RollingSupplyEncoderService
from ride_eta_features.transform_ver_router.contracts import TransformVersionSpec
from ride_eta_features.transform_ver_router.service import TransformVersionRouterService
from ride_eta_features.trip_watermark_gate.service import TripWatermarkGateService
from ride_eta_features.zone_prior_backfill.contracts import PriorTable
from ride_eta_features.zone_prior_backfill.service import ZonePriorBackfillService


class RideFeatureLineageService:
    """Coordinates M1..M6 via public service facades and persists verified lineage manifests."""

    def __init__(
        self,
        store: WatermarkWalStore,
        policy: dict[str, Any] | None = None,
    ) -> None:
        self._store = store
        self._policy = policy if policy is not None else load_policy()
        wm_cfg = self._policy.get("watermark", {})
        router_cfg = self._policy.get("transform_router", {})
        enc_cfg = self._policy.get("rolling_encoder", {})

        self.watermark_gate = TripWatermarkGateService(
            store=store,
            default_allowed_lateness_sec=float(wm_cfg.get("allowed_lateness_sec", 45.0)),
        )
        self.isolator = DelayedPingIsolatorService(store=store)
        self.version_router = TransformVersionRouterService(
            store=store,
            default_family=str(router_cfg.get("default_family", "dispatch_supply_eta")),
        )
        self.supply_encoder = RollingSupplyEncoderService(
            store=store,
            default_eps=float(enc_cfg.get("variance_eps", 1e-6)),
            min_valid_events_fresh=int(enc_cfg.get("min_valid_events_fresh", 3)),
            max_freshness_lag_sec=float(enc_cfg.get("max_freshness_lag_sec", 120.0)),
        )
        self.prior_backfill = ZonePriorBackfillService(
            policy_section=self._policy.get("prior_backfill", {}),
        )
        self.batch_packer = DispatchBatchPackerService(
            policy_section=self._policy.get("batch_packer", {}),
        )
        self.roster_arbiter = DispatchRosterArbiterService(
            policy_section=self._policy.get("roster_arbiter", {}),
        )
        self._ledger = LineageLedgerEngine(store=store)

    def execute_pipeline(
        self,
        stream_payload: dict[str, Any],
        priors_payload: dict[str, Any] | PriorTable,
        versions_payload: dict[str, Any] | None,
        requests_payload: Sequence[dict[str, Any]],
        batch_id: str = "dispatch_batch",
        export_dir: str | Path | None = None,
        use_cache: bool = True,
    ) -> PipelineExecutionResult:
        """Run full cross-module pipeline: version route -> watermark gate -> quarantine -> encode -> backfill -> pack -> lineage."""
        cutoff = float(stream_payload["request_cutoff_ts"])
        window_sec = float(stream_payload.get("window_sec", 300.0))
        allowed_lateness = float(stream_payload.get("allowed_lateness_sec", 45.0))
        stream_id = str(stream_payload.get("stream_id", "stream_ad_hoc"))

        if versions_payload is not None:
            self.version_router.register_catalog(
                versions=versions_payload.get("versions", []),
                dag_edges=versions_payload.get("dag_edges"),
            )
            family = str(versions_payload.get("family", "dispatch_supply_eta"))
        else:
            family = str(self._policy.get("transform_router", {}).get("default_family", "dispatch_supply_eta"))

        active_version = self.version_router.resolve_active(at_ts=cutoff, family=family)
        if active_version is None:
            active_version = self.version_router.register_version(
                TransformVersionSpec(
                    version_id="v_default_runtime",
                    family=family,
                    code_version="1.0.0",
                    effective_from=cutoff - 86400.0,
                    effective_to=cutoff + 86400.0,
                    params={"window_sec": window_sec, "variance_eps": 1e-6, "clip_zscore": 5.0},
                )
            ).version

        gate_result = self.watermark_gate.gate_stream(
            events=stream_payload.get("events", []),
            request_cutoff_ts=cutoff,
            window_sec=window_sec,
            allowed_lateness_sec=allowed_lateness,
            initial_watermarks=stream_payload.get("initial_watermarks"),
            persist_watermark=True,
        )
        isolator_report = self.isolator.quarantine_from_gate(gate_result)

        prior_table = (
            priors_payload
            if isinstance(priors_payload, PriorTable)
            else PriorTable.from_dict(priors_payload)
        )
        req_zones = {str(r["zone_id"]) for r in requests_payload} | {
            str(r.get("target_zone_id", r["zone_id"])) for r in requests_payload
        }
        stream_zones = {d.event.zone_id for d in gate_result.all_decisions}
        target_zones = sorted(req_zones | stream_zones)

        encoding_result = self.supply_encoder.encode_from_gate(
            gate_result=gate_result,
            version=active_version,
            target_zones=target_zones,
            zone_to_district=prior_table.zone_to_district,
            use_cache=use_cache,
        )
        backfill_result = self.prior_backfill.resolve_from_encoding(encoding_result, prior_table)
        packed_batch = self.batch_packer.pack_requests(batch_id, requests_payload, backfill_result)
        invariance_audit = self.batch_packer.verify_invariance(batch_id, requests_payload, backfill_result)

        manifest: LineageRunManifest = self._ledger.build_and_persist_manifest(
            stream_id=stream_id,
            active_version=active_version,
            gate_result=gate_result,
            isolator_report=isolator_report,
            encoding_result=encoding_result,
            backfill_result=backfill_result,
            packed_batch=packed_batch,
            invariance_audit=invariance_audit,
            export_dir=export_dir,
        )

        return PipelineExecutionResult(
            manifest=manifest,
            gate_summary=gate_result.summary_dict(),
            isolator_summary=isolator_report.to_dict(),
            encoding_summary=encoding_result.to_dict(),
            backfill_summary=backfill_result.to_dict(),
            packed_batch=packed_batch.to_dict(),
            invariance_audit=invariance_audit.to_dict(),
        )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self._ledger.get_run(run_id)

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._ledger.list_runs(limit=limit)

    def export_run(self, run_id: str, output_path: str | Path) -> Path:
        return self._ledger.export_run_atomic(run_id, output_path)

    # ------------------------------------------------- dispatch roster arbitration

    def pack_adjacent_batches(
        self,
        stream_payload: dict[str, Any],
        priors_payload: dict[str, Any] | PriorTable,
        versions_payload: dict[str, Any] | None,
        batch_requests: Sequence[tuple[str, Sequence[dict[str, Any]]]],
        export_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Pack an adjacent pair of dispatch batches through the existing entry and arbitrate drivers.

        Each batch is packed independently with the existing ``dispatch_batch_packer`` entry,
        then every batch's candidate drivers are claimed in the two-adjacent-batch slot ledger.
        Returns the packed batches, the publishable driver roster, and every deferred claim.
        """
        packed_batches: dict[str, Any] = {}
        submissions: dict[str, BatchSubmissionResult] = {}
        for batch_id, requests_payload in batch_requests:
            packed = self.batch_packer.pack_requests(
                str(batch_id),
                requests_payload,
                self._zones_from(stream_payload, priors_payload, versions_payload, requests_payload),
            )
            packed_batches[str(batch_id)] = packed.to_dict()
            submissions[str(batch_id)] = self.roster_arbiter.submit_packed_batch(
                str(batch_id), packed
            )

        plan = self.roster_arbiter.plan()
        return {
            "packed_batches": packed_batches,
            "submissions": {batch_id: result.to_dict() for batch_id, result in submissions.items()},
            "roster_plan": plan.to_dict(),
        }

    def _zones_from(
        self,
        stream_payload: dict[str, Any],
        priors_payload: dict[str, Any] | PriorTable,
        versions_payload: dict[str, Any] | None,
        requests_payload: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        """Resolve zone features for one batch via the same pipeline stages used by ``execute_pipeline``."""
        cutoff = float(stream_payload["request_cutoff_ts"])
        window_sec = float(stream_payload.get("window_sec", 300.0))
        allowed_lateness = float(stream_payload.get("allowed_lateness_sec", 45.0))

        if versions_payload is not None:
            self.version_router.register_catalog(
                versions=versions_payload.get("versions", []),
                dag_edges=versions_payload.get("dag_edges"),
            )
            family = str(versions_payload.get("family", "dispatch_supply_eta"))
        else:
            family = str(self._policy.get("transform_router", {}).get("default_family", "dispatch_supply_eta"))
        active_version = self.version_router.resolve_active(at_ts=cutoff, family=family)
        if active_version is None:
            active_version = self.version_router.register_version(
                TransformVersionSpec(
                    version_id="v_default_runtime",
                    family=family,
                    code_version="1.0.0",
                    effective_from=cutoff - 86400.0,
                    effective_to=cutoff + 86400.0,
                    params={"window_sec": window_sec, "variance_eps": 1e-6, "clip_zscore": 5.0},
                )
            ).version

        gate_result = self.watermark_gate.gate_stream(
            events=stream_payload.get("events", []),
            request_cutoff_ts=cutoff,
            window_sec=window_sec,
            allowed_lateness_sec=allowed_lateness,
            initial_watermarks=stream_payload.get("initial_watermarks"),
            persist_watermark=False,
        )
        prior_table = (
            priors_payload
            if isinstance(priors_payload, PriorTable)
            else PriorTable.from_dict(priors_payload)
        )
        req_zones = {str(r["zone_id"]) for r in requests_payload} | {
            str(r.get("target_zone_id", r["zone_id"])) for r in requests_payload
        }
        stream_zones = {d.event.zone_id for d in gate_result.all_decisions}
        encoding_result = self.supply_encoder.encode_from_gate(
            gate_result=gate_result,
            version=active_version,
            target_zones=sorted(req_zones | stream_zones),
            zone_to_district=prior_table.zone_to_district,
        )
        backfill_result = self.prior_backfill.resolve_from_encoding(encoding_result, prior_table)
        return backfill_result.resolved_zones

    def submit_batch(
        self,
        batch_id: str,
        claims: Sequence[Any],
        submission_seq: int | None = None,
    ) -> BatchSubmissionResult:
        return self.roster_arbiter.submit(batch_id, claims, submission_seq=submission_seq)

    def mark_batch_in_flight(self, batch_id: str) -> BatchTransitionResult:
        return self.roster_arbiter.mark_in_flight(batch_id)

    def confirm_batch(self, batch_id: str) -> BatchTransitionResult:
        return self.roster_arbiter.confirm(batch_id)

    def fail_batch(self, batch_id: str, reason: str = "BATCH_FAILED") -> BatchTransitionResult:
        return self.roster_arbiter.fail(batch_id, reason=reason)

    def withdraw_batch(self, batch_id: str, reason: str = "BATCH_WITHDRAWN") -> BatchTransitionResult:
        return self.roster_arbiter.withdraw(batch_id, reason=reason)

    def publish_batch_roster(self, batch_id: str | None = None) -> RosterPublishResult:
        return self.roster_arbiter.publish(batch_id)

    def roster_plan(self) -> RosterPlan:
        return self.roster_arbiter.plan()

    def get_batch_view(self, batch_id: str) -> BatchView | None:
        return self.roster_arbiter.batch(batch_id)

    def list_published_rosters(self) -> list[PublishedRoster]:
        return self.roster_arbiter.rosters()
