"""Data contracts for real-time feature operator generations, window overlap checks, and DAG fingerprints."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class VersionConflictError(ValueError):
    """Raised when a candidate transform version overlaps an active effective window."""

    def __init__(self, version_id: str, conflicting_ids: list[str], message: str) -> None:
        super().__init__(message)
        self.version_id = version_id
        self.conflicting_ids = list(conflicting_ids)


class DagCycleError(ValueError):
    """Raised when a feature transform dependency graph contains a cycle."""

    def __init__(self, cycle_path: list[str]) -> None:
        self.cycle_path = list(cycle_path)
        super().__init__(f"Feature transform DAG cycle detected: {' -> '.join(cycle_path)}")


@dataclass(frozen=True)
class TransformVersionSpec:
    """Immutable descriptor of one feature operator generation and its half-open effective window."""

    version_id: str
    family: str
    code_version: str
    effective_from: float
    effective_to: float
    params: dict[str, Any] = field(default_factory=dict)
    upstream_nodes: tuple[str, ...] = field(default_factory=tuple)
    config_fingerprint: str = ""
    status: str = "ACTIVE"

    def __post_init__(self) -> None:
        if self.effective_to <= self.effective_from:
            raise ValueError(
                f"Version {self.version_id} has invalid half-open interval "
                f"[{self.effective_from}, {self.effective_to})."
            )

    def covers_timestamp(self, ts: float) -> bool:
        """Return True iff ts falls in [effective_from, effective_to)."""
        return self.effective_from <= ts < self.effective_to

    def overlaps(self, other: "TransformVersionSpec") -> bool:
        """Return True iff two half-open intervals [a, b) and [c, d) share any point."""
        if self.family != other.family:
            return False
        return self.effective_from < other.effective_to and other.effective_from < self.effective_to

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TransformVersionSpec":
        return cls(
            version_id=str(raw["version_id"]),
            family=str(raw.get("family", "dispatch_supply_eta")),
            code_version=str(raw["code_version"]),
            effective_from=float(raw["effective_from"]),
            effective_to=float(raw["effective_to"]),
            params=dict(raw.get("params") or {}),
            upstream_nodes=tuple(str(n) for n in (raw.get("upstream_nodes") or ())),
            config_fingerprint=str(raw.get("config_fingerprint", "")),
            status=str(raw.get("status", "ACTIVE")),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["upstream_nodes"] = list(self.upstream_nodes)
        return payload


@dataclass(frozen=True)
class VersionRegistrationResult:
    """Outcome of attempting to publish a feature transform version."""

    accepted: bool
    status: str
    version: TransformVersionSpec
    conflicting_version_ids: tuple[str, ...] = field(default_factory=tuple)
    invalidated_cache_rows: int = 0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "status": self.status,
            "version": self.version.to_dict(),
            "conflicting_version_ids": list(self.conflicting_version_ids),
            "invalidated_cache_rows": self.invalidated_cache_rows,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DagValidationResult:
    """Topological validation outcome for a multi-stage feature computation DAG."""

    is_acyclic: bool
    topological_order: tuple[str, ...] = field(default_factory=tuple)
    cycle_path: tuple[str, ...] = field(default_factory=tuple)
    dag_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_acyclic": self.is_acyclic,
            "topological_order": list(self.topological_order),
            "cycle_path": list(self.cycle_path),
            "dag_digest": self.dag_digest,
        }
