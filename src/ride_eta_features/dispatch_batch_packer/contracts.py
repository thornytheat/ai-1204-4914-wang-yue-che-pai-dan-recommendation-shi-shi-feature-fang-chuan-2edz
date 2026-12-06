"""Data contracts for variable-length dispatch trajectory packing and batch invariance auditing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class DispatchFeatureRequest:
    """One candidate driver-order dispatch recommendation feature request."""

    request_id: str
    driver_id: str
    zone_id: str
    target_zone_id: str
    route_detour_km: float
    trajectory_steps: tuple[tuple[float, float, float, float, float], ...]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DispatchFeatureRequest":
        steps = tuple(
            tuple(float(v) for v in step)
            for step in (raw.get("trajectory_steps") or ())
        )
        for idx, step in enumerate(steps):
            if len(step) != 5:
                raise ValueError(
                    f"Request {raw['request_id']} trajectory_steps[{idx}] must have 5 dimensions."
                )
        return cls(
            request_id=str(raw["request_id"]),
            driver_id=str(raw["driver_id"]),
            zone_id=str(raw["zone_id"]),
            target_zone_id=str(raw.get("target_zone_id", raw["zone_id"])),
            route_detour_km=float(raw.get("route_detour_km", 0.0)),
            trajectory_steps=steps,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "driver_id": self.driver_id,
            "zone_id": self.zone_id,
            "target_zone_id": self.target_zone_id,
            "route_detour_km": self.route_detour_km,
            "trajectory_steps": [list(step) for step in self.trajectory_steps],
        }


@dataclass(frozen=True)
class PackedDispatchItem:
    """Single packed dispatch request with padded trajectory tensor, mask, and pooled representation."""

    request_id: str
    driver_id: str
    zone_id: str
    target_zone_id: str
    zone_tier: str
    ood_rejected: bool
    seq_len: int
    padded_len: int
    valid_mask: tuple[int, ...]
    padded_steps: tuple[tuple[float, ...], ...]
    pooled_trajectory: tuple[float, ...]
    fused_feature_vector: tuple[float, ...]
    dispatch_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "driver_id": self.driver_id,
            "zone_id": self.zone_id,
            "target_zone_id": self.target_zone_id,
            "zone_tier": self.zone_tier,
            "ood_rejected": self.ood_rejected,
            "seq_len": self.seq_len,
            "padded_len": self.padded_len,
            "valid_mask": list(self.valid_mask),
            "padded_steps": [list(row) for row in self.padded_steps],
            "pooled_trajectory": list(self.pooled_trajectory),
            "fused_feature_vector": list(self.fused_feature_vector),
            "dispatch_score": self.dispatch_score,
        }


@dataclass(frozen=True)
class DispatchFeatureBatch:
    """Uniformly padded dispatch batch ready for downstream ETA and ranking inference."""

    batch_id: str
    version_id: str
    config_fingerprint: str
    batch_size: int
    padded_seq_len: int
    feature_dim: int
    items: tuple[PackedDispatchItem, ...] = field(default_factory=tuple)
    batch_checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "version_id": self.version_id,
            "config_fingerprint": self.config_fingerprint,
            "batch_size": self.batch_size,
            "padded_seq_len": self.padded_seq_len,
            "feature_dim": self.feature_dim,
            "batch_checksum": self.batch_checksum,
            "items": [item.to_dict() for item in self.items],
        }


@dataclass(frozen=True)
class BatchInvarianceAudit:
    """Parity report verifying batch=1 individual packing matches dynamically padded batch packing."""

    batch_size: int
    padded_seq_len: int
    atol: float
    max_vector_abs_diff: float
    max_score_abs_diff: float
    passed: bool
    per_request_diffs: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
