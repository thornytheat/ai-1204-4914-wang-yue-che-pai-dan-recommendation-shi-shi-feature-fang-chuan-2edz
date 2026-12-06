"""Core version effective-window conflict detector, DAG validator, and config fingerprint engine."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from ride_eta_features.core.watermark_wal_db import WatermarkWalStore, canonical_digest
from ride_eta_features.transform_ver_router.contracts import (
    DagCycleError,
    DagValidationResult,
    TransformVersionSpec,
    VersionConflictError,
    VersionRegistrationResult,
)


class TransformVersionEngine:
    """Manages SQLite WAL version generations, half-open overlap guards, and cache invalidation."""

    def __init__(self, store: WatermarkWalStore) -> None:
        self._store = store

    @staticmethod
    def compute_fingerprint(
        spec: TransformVersionSpec,
        upstream_digests: dict[str, str] | None = None,
    ) -> str:
        """Compute deterministic SHA-256 fingerprint over code version, params, and upstream digests."""
        resolved_upstream = {
            node: (upstream_digests or {}).get(node, "base")
            for node in sorted(spec.upstream_nodes)
        }
        payload = {
            "family": spec.family,
            "version_id": spec.version_id,
            "code_version": spec.code_version,
            "params": spec.params,
            "upstream": resolved_upstream,
        }
        return canonical_digest(payload)

    @staticmethod
    def validate_dag(dag_edges: dict[str, list[str]], raise_on_cycle: bool = False) -> DagValidationResult:
        """Detect cycles via 3-color DFS and return deterministic topological order."""
        nodes = sorted(set(dag_edges.keys()) | {dep for deps in dag_edges.values() for dep in deps})
        color: dict[str, int] = {n: 0 for n in nodes}
        stack: list[str] = []
        topo: list[str] = []
        found_cycle: list[str] = []

        def dfs(node: str) -> bool:
            color[node] = 1
            stack.append(node)
            for dep in sorted(dag_edges.get(node, [])):
                if color[dep] == 1:
                    idx = stack.index(dep)
                    found_cycle.extend(stack[idx:] + [dep])
                    return False
                if color[dep] == 0:
                    if not dfs(dep):
                        return False
            stack.pop()
            color[node] = 2
            topo.append(node)
            return True

        for n in nodes:
            if color[n] == 0:
                if not dfs(n):
                    if raise_on_cycle:
                        raise DagCycleError(found_cycle)
                    return DagValidationResult(
                        is_acyclic=False,
                        topological_order=(),
                        cycle_path=tuple(found_cycle),
                        dag_digest="",
                    )

        dag_digest = canonical_digest({k: sorted(v) for k, v in dag_edges.items()})
        return DagValidationResult(
            is_acyclic=True,
            topological_order=tuple(topo),
            cycle_path=(),
            dag_digest=dag_digest,
        )

    def list_versions(self, family: str | None = None) -> list[TransformVersionSpec]:
        clauses = "WHERE family = ?" if family is not None else ""
        params = (family,) if family is not None else ()
        with self._store.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT version_id, family, code_version, effective_from, effective_to,
                       config_fingerprint, params_json, upstream_json, status
                FROM transform_versions
                {clauses}
                ORDER BY effective_from ASC, version_id ASC
                """,
                params,
            ).fetchall()
        return [
            TransformVersionSpec(
                version_id=str(r["version_id"]),
                family=str(r["family"]),
                code_version=str(r["code_version"]),
                effective_from=float(r["effective_from"]),
                effective_to=float(r["effective_to"]),
                config_fingerprint=str(r["config_fingerprint"]),
                params=json.loads(str(r["params_json"])),
                upstream_nodes=tuple(json.loads(str(r["upstream_json"]))),
                status=str(r["status"]),
            )
            for r in rows
        ]

    def find_overlaps(self, candidate: TransformVersionSpec) -> list[TransformVersionSpec]:
        """Find existing active versions whose [effective_from, effective_to) overlaps candidate."""
        existing = self.list_versions(family=candidate.family)
        conflicts: list[TransformVersionSpec] = []
        for spec in existing:
            if spec.version_id == candidate.version_id:
                continue
            if spec.status != "ACTIVE":
                continue
            if candidate.overlaps(spec):
                conflicts.append(spec)
        return conflicts

    def invalidate_stale_cache(self, active_version: TransformVersionSpec) -> int:
        """Delete cached zone aggregates whose fingerprint mismatches active_version."""
        with self._store.connection() as conn:
            cursor = conn.execute(
                """
                DELETE FROM feature_cache_meta
                WHERE version_id = ? AND config_fingerprint != ?
                """,
                (active_version.version_id, active_version.config_fingerprint),
            )
            return int(cursor.rowcount)

    def register_version(
        self,
        spec: TransformVersionSpec,
        upstream_digests: dict[str, str] | None = None,
        reject_overlap: bool = True,
        raise_on_conflict: bool = False,
    ) -> VersionRegistrationResult:
        """Register or update a feature version with overlap interception and stale cache invalidation."""
        fingerprint = self.compute_fingerprint(spec, upstream_digests=upstream_digests)
        stamped = replace(spec, config_fingerprint=fingerprint)

        conflicts = self.find_overlaps(stamped)
        if conflicts and reject_overlap:
            conflict_ids = [c.version_id for c in conflicts]
            reason = (
                f"Effective interval [{stamped.effective_from}, {stamped.effective_to}) "
                f"overlaps active version(s): {', '.join(conflict_ids)}"
            )
            if raise_on_conflict:
                raise VersionConflictError(stamped.version_id, conflict_ids, reason)
            flagged = replace(stamped, status="CONFLICT_BLOCKED")
            return VersionRegistrationResult(
                accepted=False,
                status="CONFLICT_BLOCKED",
                version=flagged,
                conflicting_version_ids=tuple(conflict_ids),
                invalidated_cache_rows=0,
                reason=reason,
            )

        now_ts = self._store.now_ts()
        with self._store.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO transform_versions (
                    version_id, family, code_version, effective_from, effective_to,
                    config_fingerprint, params_json, upstream_json, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stamped.version_id,
                    stamped.family,
                    stamped.code_version,
                    stamped.effective_from,
                    stamped.effective_to,
                    stamped.config_fingerprint,
                    json.dumps(stamped.params, sort_keys=True, ensure_ascii=False),
                    json.dumps(list(stamped.upstream_nodes), ensure_ascii=False),
                    stamped.status,
                    now_ts,
                ),
            )

        invalidated = self.invalidate_stale_cache(stamped)
        return VersionRegistrationResult(
            accepted=True,
            status="REGISTERED",
            version=stamped,
            conflicting_version_ids=(),
            invalidated_cache_rows=invalidated,
            reason="Registered without effective-window overlap.",
        )

    def resolve_active_version(self, family: str, at_ts: float) -> TransformVersionSpec | None:
        """Resolve the unique active version covering at_ts in [effective_from, effective_to)."""
        matches = [
            spec
            for spec in self.list_versions(family=family)
            if spec.status == "ACTIVE" and spec.covers_timestamp(at_ts)
        ]
        if len(matches) > 1:
            ids = [m.version_id for m in matches]
            raise VersionConflictError(
                ids[0],
                ids[1:],
                f"Ambiguous overlapping versions active at {at_ts}: {', '.join(ids)}",
            )
        return matches[0] if matches else None

    def update_version_params(
        self,
        version_id: str,
        new_params: dict[str, Any],
        upstream_digests: dict[str, str] | None = None,
    ) -> VersionRegistrationResult:
        """Mutate hyperparameters of a version, regenerating config fingerprint and invalidating cache."""
        existing = [v for v in self.list_versions() if v.version_id == version_id]
        if not existing:
            raise KeyError(f"Transform version not found: {version_id}")
        updated_spec = replace(existing[0], params=dict(new_params))
        return self.register_version(updated_spec, upstream_digests=upstream_digests)
