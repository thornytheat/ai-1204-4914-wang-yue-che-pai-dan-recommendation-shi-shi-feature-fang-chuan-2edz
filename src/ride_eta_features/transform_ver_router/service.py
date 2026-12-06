"""Public facade service for feature operator generation routing and fingerprint cache invalidation."""

from __future__ import annotations

from typing import Any, Sequence

from ride_eta_features.core.watermark_wal_db import WatermarkWalStore
from ride_eta_features.transform_ver_router.contracts import (
    DagValidationResult,
    TransformVersionSpec,
    VersionRegistrationResult,
)
from ride_eta_features.transform_ver_router.version_engine import TransformVersionEngine


class TransformVersionRouterService:
    """Public service managing feature transform versions, overlap blocking, and DAG validation."""

    def __init__(self, store: WatermarkWalStore, default_family: str = "dispatch_supply_eta") -> None:
        self._store = store
        self._engine = TransformVersionEngine(store)
        self._default_family = default_family

    def validate_transform_dag(
        self,
        dag_edges: dict[str, list[str]],
        raise_on_cycle: bool = False,
    ) -> DagValidationResult:
        """Verify feature transformation dependency graph is acyclic and compute its digest."""
        return self._engine.validate_dag(dag_edges, raise_on_cycle=raise_on_cycle)

    def register_version(
        self,
        spec: TransformVersionSpec | dict[str, Any],
        upstream_digests: dict[str, str] | None = None,
        reject_overlap: bool = True,
        raise_on_conflict: bool = False,
    ) -> VersionRegistrationResult:
        """Publish one transform version generation with overlap guard and stale cache eviction."""
        parsed = spec if isinstance(spec, TransformVersionSpec) else TransformVersionSpec.from_dict(spec)
        return self._engine.register_version(
            parsed,
            upstream_digests=upstream_digests,
            reject_overlap=reject_overlap,
            raise_on_conflict=raise_on_conflict,
        )

    def register_catalog(
        self,
        versions: Sequence[TransformVersionSpec | dict[str, Any]],
        dag_edges: dict[str, list[str]] | None = None,
    ) -> dict[str, Any]:
        """Validate optional DAG and publish an ordered catalog of feature transform versions."""
        dag_result: DagValidationResult | None = None
        upstream_digests: dict[str, str] = {}
        if dag_edges is not None:
            dag_result = self._engine.validate_dag(dag_edges, raise_on_cycle=True)
            for node in dag_result.topological_order:
                upstream_digests[node] = dag_result.dag_digest[:16]

        outcomes = [
            self.register_version(v, upstream_digests=upstream_digests, reject_overlap=True)
            for v in versions
        ]
        return {
            "dag": dag_result.to_dict() if dag_result is not None else None,
            "registered_count": sum(1 for o in outcomes if o.accepted),
            "conflict_count": sum(1 for o in outcomes if not o.accepted),
            "outcomes": [o.to_dict() for o in outcomes],
        }

    def resolve_active(
        self,
        at_ts: float,
        family: str | None = None,
    ) -> TransformVersionSpec | None:
        """Resolve the single active version covering at_ts in [effective_from, effective_to)."""
        return self._engine.resolve_active_version(family or self._default_family, float(at_ts))

    def update_params(
        self,
        version_id: str,
        new_params: dict[str, Any],
        upstream_digests: dict[str, str] | None = None,
    ) -> VersionRegistrationResult:
        """Update version hyperparameters, changing config fingerprint and evicting stale cache."""
        return self._engine.update_version_params(
            version_id=version_id,
            new_params=new_params,
            upstream_digests=upstream_digests,
        )

    def list_versions(self, family: str | None = None) -> list[dict[str, Any]]:
        """List all persisted transform versions in chronological order."""
        return [spec.to_dict() for spec in self._engine.list_versions(family=family)]
