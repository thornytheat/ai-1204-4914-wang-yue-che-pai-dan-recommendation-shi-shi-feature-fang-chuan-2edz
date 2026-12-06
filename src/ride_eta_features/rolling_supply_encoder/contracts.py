"""Data contracts for Welford rolling supply/demand zone feature snapshots and cache state."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class ZoneFreshnessStatus(str, Enum):
    """Freshness classification of a zone's rolling supply window."""

    FRESH = "FRESH"
    SPARSE_DEGRADED = "SPARSE_DEGRADED"
    TIMED_OUT_EMPTY = "TIMED_OUT_EMPTY"


class CacheLookupStatus(str, Enum):
    """Cache resolution outcome tied to active transform config_fingerprint."""

    CACHE_HIT = "CACHE_HIT"
    CACHE_MISS_COMPUTED = "CACHE_MISS_COMPUTED"
    CACHE_INVALIDATED_VERSION_CHANGE = "CACHE_INVALIDATED_VERSION_CHANGE"


@dataclass(frozen=True)
class WelfordStats:
    """Single-pass Welford accumulator output for one scalar feature channel."""

    count: int
    mean: float
    variance: float
    std_eps: float
    min_value: float
    max_value: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ZoneFeatureSnapshot:
    """Encoded rolling-window supply/demand feature state for one zone."""

    zone_id: str
    district_id: str
    version_id: str
    config_fingerprint: str
    window_start: float
    window_end: float
    valid_event_count: int
    latest_event_ts: float | None
    freshness_lag_sec: float | None
    freshness_status: ZoneFreshnessStatus
    cache_status: CacheLookupStatus
    raw_means: tuple[float, ...] = field(default_factory=tuple)
    raw_variances: tuple[float, ...] = field(default_factory=tuple)
    raw_stds: tuple[float, ...] = field(default_factory=tuple)
    normalized_latest: tuple[float, ...] = field(default_factory=tuple)
    normalized_sensitivity: tuple[float, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "district_id": self.district_id,
            "version_id": self.version_id,
            "config_fingerprint": self.config_fingerprint,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "valid_event_count": self.valid_event_count,
            "latest_event_ts": self.latest_event_ts,
            "freshness_lag_sec": self.freshness_lag_sec,
            "freshness_status": self.freshness_status.value,
            "cache_status": self.cache_status.value,
            "raw_means": list(self.raw_means),
            "raw_variances": list(self.raw_variances),
            "raw_stds": list(self.raw_stds),
            "normalized_latest": list(self.normalized_latest),
            "normalized_sensitivity": list(self.normalized_sensitivity),
        }

    @classmethod
    def from_cache_dict(
        cls,
        raw: dict[str, Any],
        cache_status: CacheLookupStatus,
    ) -> "ZoneFeatureSnapshot":
        return cls(
            zone_id=str(raw["zone_id"]),
            district_id=str(raw["district_id"]),
            version_id=str(raw["version_id"]),
            config_fingerprint=str(raw["config_fingerprint"]),
            window_start=float(raw["window_start"]),
            window_end=float(raw["window_end"]),
            valid_event_count=int(raw["valid_event_count"]),
            latest_event_ts=None if raw["latest_event_ts"] is None else float(raw["latest_event_ts"]),
            freshness_lag_sec=None if raw["freshness_lag_sec"] is None else float(raw["freshness_lag_sec"]),
            freshness_status=ZoneFreshnessStatus(str(raw["freshness_status"])),
            cache_status=cache_status,
            raw_means=tuple(float(v) for v in raw["raw_means"]),
            raw_variances=tuple(float(v) for v in raw["raw_variances"]),
            raw_stds=tuple(float(v) for v in raw["raw_stds"]),
            normalized_latest=tuple(float(v) for v in raw["normalized_latest"]),
            normalized_sensitivity=tuple(float(v) for v in raw["normalized_sensitivity"]),
        )


@dataclass(frozen=True)
class ZoneEncodingBatchResult:
    """Batch output across all target zones with cache invalidation diagnostics."""

    version_id: str
    config_fingerprint: str
    snapshots: dict[str, ZoneFeatureSnapshot] = field(default_factory=dict)
    cache_hits: int = 0
    cache_misses: int = 0
    cache_invalidations: int = 0
    total_valid_events_encoded: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "config_fingerprint": self.config_fingerprint,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_invalidations": self.cache_invalidations,
            "total_valid_events_encoded": self.total_valid_events_encoded,
            "zone_count": len(self.snapshots),
            "snapshots": {z: snap.to_dict() for z, snap in sorted(self.snapshots.items())},
        }
