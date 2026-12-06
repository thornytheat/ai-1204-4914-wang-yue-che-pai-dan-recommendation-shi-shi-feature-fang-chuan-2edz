"""Public facade service for batch-invariant dispatch recommendation feature packing."""

from __future__ import annotations

from typing import Any, Sequence

from ride_eta_features.dispatch_batch_packer.batch_packer import BatchPackerEngine
from ride_eta_features.dispatch_batch_packer.contracts import (
    BatchInvarianceAudit,
    DispatchFeatureBatch,
    DispatchFeatureRequest,
)
from ride_eta_features.zone_prior_backfill.contracts import (
    BackfillBatchResult,
    ResolvedZoneFeature,
)


class DispatchBatchPackerService:
    """Public service packing variable-length driver trajectory requests with batch invariance guarantees."""

    def __init__(self, policy_section: dict[str, Any] | None = None) -> None:
        cfg = policy_section or {}
        weights = cfg.get("scoring_weights", [0.28, -0.22, -0.31, 0.19, 0.14])
        self._engine = BatchPackerEngine(
            pad_value=float(cfg.get("pad_value", 0.0)),
            max_seq_len=int(cfg.get("max_seq_len", 16)),
            invariance_atol=float(cfg.get("invariance_atol", 1e-6)),
            scoring_weights=[float(w) for w in weights],
        )

    @staticmethod
    def _parse_requests(
        requests: Sequence[DispatchFeatureRequest | dict[str, Any]],
    ) -> list[DispatchFeatureRequest]:
        return [
            r if isinstance(r, DispatchFeatureRequest) else DispatchFeatureRequest.from_dict(r)
            for r in requests
        ]

    def pack_requests(
        self,
        batch_id: str,
        requests: Sequence[DispatchFeatureRequest | dict[str, Any]],
        backfill_or_zones: BackfillBatchResult | dict[str, ResolvedZoneFeature],
        explicit_padded_len: int | None = None,
    ) -> DispatchFeatureBatch:
        """Pack dispatch requests using resolved zone features with dynamic sequence padding."""
        resolved_zones = (
            backfill_or_zones.resolved_zones
            if isinstance(backfill_or_zones, BackfillBatchResult)
            else backfill_or_zones
        )
        parsed = self._parse_requests(requests)
        return self._engine.pack_batch(
            batch_id=batch_id,
            requests=parsed,
            resolved_zones=resolved_zones,
            explicit_padded_len=explicit_padded_len,
        )

    def verify_invariance(
        self,
        batch_id: str,
        requests: Sequence[DispatchFeatureRequest | dict[str, Any]],
        backfill_or_zones: BackfillBatchResult | dict[str, ResolvedZoneFeature],
    ) -> BatchInvarianceAudit:
        """Verify batch=1 vs mixed-length padded batch parity within tolerance."""
        resolved_zones = (
            backfill_or_zones.resolved_zones
            if isinstance(backfill_or_zones, BackfillBatchResult)
            else backfill_or_zones
        )
        parsed = self._parse_requests(requests)
        return self._engine.audit_batch_invariance(
            batch_id=batch_id,
            requests=parsed,
            resolved_zones=resolved_zones,
        )
