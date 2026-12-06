"""Welford single-pass rolling variance encoder and fingerprint-aware SQLite WAL cache engine."""

from __future__ import annotations

import json
import math
from typing import Sequence

from ride_eta_features.core.watermark_wal_db import FEATURE_ORDER, WatermarkWalStore
from ride_eta_features.rolling_supply_encoder.contracts import (
    CacheLookupStatus,
    WelfordStats,
    ZoneEncodingBatchResult,
    ZoneFeatureSnapshot,
    ZoneFreshnessStatus,
)
from ride_eta_features.transform_ver_router.contracts import TransformVersionSpec
from ride_eta_features.trip_watermark_gate.contracts import TripTelemetryEvent, WindowSpec


class WelfordSupplyEncoderEngine:
    """Computes numerically stable Welford rolling stats with fingerprint-bound SQLite caching."""

    def __init__(
        self,
        store: WatermarkWalStore,
        default_eps: float = 1e-6,
        min_valid_events_fresh: int = 3,
        max_freshness_lag_sec: float = 120.0,
    ) -> None:
        self._store = store
        self._default_eps = float(default_eps)
        self._min_valid_events_fresh = int(min_valid_events_fresh)
        self._max_freshness_lag_sec = float(max_freshness_lag_sec)

    @staticmethod
    def welford_accumulate(values: Sequence[float], eps: float = 1e-6) -> WelfordStats:
        """Single-pass Welford mean and variance preventing catastrophic cancellation and 0-div."""
        if eps <= 0.0:
            raise ValueError("Variance protection eps must be strictly positive.")
        if not values:
            return WelfordStats(
                count=0,
                mean=0.0,
                variance=0.0,
                std_eps=math.sqrt(eps),
                min_value=0.0,
                max_value=0.0,
            )
        count = 0
        mean = 0.0
        m2 = 0.0
        lo = float(values[0])
        hi = float(values[0])
        for raw_val in values:
            x = float(raw_val)
            count += 1
            delta = x - mean
            mean += delta / count
            delta2 = x - mean
            m2 += delta * delta2
            if x < lo:
                lo = x
            if x > hi:
                hi = x
        variance = max(0.0, m2 / count)
        std_eps = math.sqrt(variance + eps)
        return WelfordStats(
            count=count,
            mean=mean,
            variance=variance,
            std_eps=std_eps,
            min_value=lo,
            max_value=hi,
        )

    @classmethod
    def normalize_vector_welford(
        cls,
        matrix: Sequence[Sequence[float]],
        eps: float = 1e-6,
        clip_zscore: float = 5.0,
    ) -> tuple[list[WelfordStats], tuple[float, ...], tuple[float, ...]]:
        """Compute per-column Welford stats, normalized latest sample, and finite sensitivity dz/dx."""
        dim = len(FEATURE_ORDER)
        if not matrix:
            empty_stats = [cls.welford_accumulate([], eps=eps) for _ in range(dim)]
            zeros = tuple(0.0 for _ in range(dim))
            return empty_stats, zeros, zeros

        stats_list: list[WelfordStats] = []
        norm_latest: list[float] = []
        sensitivities: list[float] = []
        n = len(matrix)
        latest_row = matrix[-1]

        for col in range(dim):
            col_vals = [float(row[col]) for row in matrix]
            st = cls.welford_accumulate(col_vals, eps=eps)
            stats_list.append(st)
            z_raw = (float(latest_row[col]) - st.mean) / st.std_eps
            z_clipped = max(-clip_zscore, min(clip_zscore, z_raw))
            norm_latest.append(round(z_clipped, 8))

            # Analytical sensitivity of LayerNorm/Z-score with eps inside sqrt(var + eps):
            # dz_last / dx_last = ((1 - 1/n) / std_eps) - ((x_last - mean)^2 / (n * std_eps^3))
            inv_std = 1.0 / st.std_eps
            if n <= 1:
                grad = 0.0
            else:
                centered = float(latest_row[col]) - st.mean
                grad = ((1.0 - 1.0 / n) * inv_std) - ((centered * centered) / (n * (st.std_eps ** 3)))
            if not math.isfinite(grad):
                grad = 0.0
            sensitivities.append(round(grad, 8))

        return stats_list, tuple(norm_latest), tuple(sensitivities)

    @staticmethod
    def _transform_event_vector(event: TripTelemetryEvent, version: TransformVersionSpec) -> tuple[float, ...]:
        """Apply version-specific non-linear shaping (e.g., surge_power) before rolling Welford aggregation."""
        surge_power = float(version.params.get("surge_power", 1.0))
        base = event.feature_vector()
        surge_shaped = math.copysign(abs(base[0]) ** surge_power, base[0])
        return (surge_shaped, base[1], base[2], base[3], base[4])

    @staticmethod
    def _cache_key(zone_id: str, window: WindowSpec) -> str:
        return f"{zone_id}:{window.window_start:.3f}:{window.window_end:.3f}"

    def _lookup_cache(
        self,
        zone_id: str,
        window: WindowSpec,
        version: TransformVersionSpec,
        expected_event_count: int,
    ) -> tuple[CacheLookupStatus, ZoneFeatureSnapshot | None]:
        """Check SQLite feature_cache_meta and invalidate if config_fingerprint changed."""
        key = self._cache_key(zone_id, window)
        with self._store.connection() as conn:
            row = conn.execute(
                """
                SELECT version_id, config_fingerprint, valid_event_count, stats_json
                FROM feature_cache_meta
                WHERE cache_key = ?
                """,
                (key,),
            ).fetchone()
            if row is None:
                return CacheLookupStatus.CACHE_MISS_COMPUTED, None

            cached_fp = str(row["config_fingerprint"])
            cached_vid = str(row["version_id"])
            cached_cnt = int(row["valid_event_count"])
            if cached_fp != version.config_fingerprint or cached_vid != version.version_id:
                conn.execute("DELETE FROM feature_cache_meta WHERE cache_key = ?", (key,))
                return CacheLookupStatus.CACHE_INVALIDATED_VERSION_CHANGE, None
            if cached_cnt != expected_event_count:
                conn.execute("DELETE FROM feature_cache_meta WHERE cache_key = ?", (key,))
                return CacheLookupStatus.CACHE_MISS_COMPUTED, None

            payload = json.loads(str(row["stats_json"]))
            snap = ZoneFeatureSnapshot.from_cache_dict(payload, cache_status=CacheLookupStatus.CACHE_HIT)
            return CacheLookupStatus.CACHE_HIT, snap

    def _store_cache(self, snapshot: ZoneFeatureSnapshot, window: WindowSpec) -> None:
        key = self._cache_key(snapshot.zone_id, window)
        now_ts = self._store.now_ts()
        with self._store.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO feature_cache_meta (
                    cache_key, zone_id, version_id, config_fingerprint,
                    window_start, window_end, valid_event_count, stats_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    snapshot.zone_id,
                    snapshot.version_id,
                    snapshot.config_fingerprint,
                    window.window_start,
                    window.window_end,
                    snapshot.valid_event_count,
                    json.dumps(snapshot.to_dict(), sort_keys=True, ensure_ascii=False),
                    now_ts,
                ),
            )

    def encode_zone(
        self,
        zone_id: str,
        district_id: str,
        valid_events: Sequence[TripTelemetryEvent],
        window: WindowSpec,
        version: TransformVersionSpec,
        use_cache: bool = True,
    ) -> ZoneFeatureSnapshot:
        """Encode one zone's valid events with Welford statistics and version-fingerprint caching."""
        ordered = sorted(valid_events, key=lambda e: (e.event_ts, e.event_id))
        cache_status = CacheLookupStatus.CACHE_MISS_COMPUTED
        if use_cache:
            cache_status, cached_snap = self._lookup_cache(zone_id, window, version, len(ordered))
            if cached_snap is not None:
                return cached_snap

        eps = float(version.params.get("variance_eps", self._default_eps))
        clip_z = float(version.params.get("clip_zscore", 5.0))
        matrix = [self._transform_event_vector(ev, version) for ev in ordered]
        stats_list, norm_latest, sensitivities = self.normalize_vector_welford(
            matrix,
            eps=eps,
            clip_zscore=clip_z,
        )

        if not ordered:
            latest_ts = None
            lag = None
            freshness = ZoneFreshnessStatus.TIMED_OUT_EMPTY
        else:
            latest_ts = ordered[-1].event_ts
            lag = round(max(0.0, window.window_end - latest_ts), 6)
            if len(ordered) >= self._min_valid_events_fresh and lag <= self._max_freshness_lag_sec:
                freshness = ZoneFreshnessStatus.FRESH
            else:
                freshness = ZoneFreshnessStatus.SPARSE_DEGRADED

        snapshot = ZoneFeatureSnapshot(
            zone_id=zone_id,
            district_id=district_id,
            version_id=version.version_id,
            config_fingerprint=version.config_fingerprint,
            window_start=window.window_start,
            window_end=window.window_end,
            valid_event_count=len(ordered),
            latest_event_ts=latest_ts,
            freshness_lag_sec=lag,
            freshness_status=freshness,
            cache_status=cache_status,
            raw_means=tuple(round(st.mean, 8) for st in stats_list),
            raw_variances=tuple(round(st.variance, 10) for st in stats_list),
            raw_stds=tuple(round(st.std_eps, 8) for st in stats_list),
            normalized_latest=norm_latest,
            normalized_sensitivity=sensitivities,
        )
        if use_cache:
            self._store_cache(snapshot, window)
        return snapshot

    def encode_zones(
        self,
        valid_events: Sequence[TripTelemetryEvent],
        target_zones: Sequence[str],
        zone_to_district: dict[str, str],
        window: WindowSpec,
        version: TransformVersionSpec,
        use_cache: bool = True,
    ) -> ZoneEncodingBatchResult:
        """Encode all requested zones plus any zone present in valid_events."""
        grouped: dict[str, list[TripTelemetryEvent]] = {}
        inferred_district: dict[str, str] = dict(zone_to_district)
        for ev in valid_events:
            grouped.setdefault(ev.zone_id, []).append(ev)
            if ev.zone_id not in inferred_district:
                inferred_district[ev.zone_id] = ev.district_id

        all_zones = sorted(set(target_zones) | set(grouped.keys()))
        snapshots: dict[str, ZoneFeatureSnapshot] = {}
        hits = 0
        misses = 0
        invalidations = 0
        encoded_events = 0

        for zid in all_zones:
            zone_events = grouped.get(zid, [])
            encoded_events += len(zone_events)
            snap = self.encode_zone(
                zone_id=zid,
                district_id=inferred_district.get(zid, "dist_unknown"),
                valid_events=zone_events,
                window=window,
                version=version,
                use_cache=use_cache,
            )
            snapshots[zid] = snap
            if snap.cache_status is CacheLookupStatus.CACHE_HIT:
                hits += 1
            elif snap.cache_status is CacheLookupStatus.CACHE_INVALIDATED_VERSION_CHANGE:
                invalidations += 1
            else:
                misses += 1

        return ZoneEncodingBatchResult(
            version_id=version.version_id,
            config_fingerprint=version.config_fingerprint,
            snapshots=snapshots,
            cache_hits=hits,
            cache_misses=misses,
            cache_invalidations=invalidations,
            total_valid_events_encoded=encoded_events,
        )
