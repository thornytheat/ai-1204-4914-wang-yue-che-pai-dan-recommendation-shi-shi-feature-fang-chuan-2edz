"""Public facade service for Welford rolling supply/demand feature encoding and cache management."""

from __future__ import annotations

from typing import Sequence

from ride_eta_features.core.watermark_wal_db import WatermarkWalStore
from ride_eta_features.rolling_supply_encoder.contracts import (
    WelfordStats,
    ZoneEncodingBatchResult,
    ZoneFeatureSnapshot,
)
from ride_eta_features.rolling_supply_encoder.welford_encoder import WelfordSupplyEncoderEngine
from ride_eta_features.transform_ver_router.contracts import TransformVersionSpec
from ride_eta_features.trip_watermark_gate.contracts import (
    TripTelemetryEvent,
    WatermarkGateBatchResult,
    WindowSpec,
)


class RollingSupplyEncoderService:
    """Public service aggregating valid in-window supply/demand events using Welford normalization."""

    def __init__(
        self,
        store: WatermarkWalStore,
        default_eps: float = 1e-6,
        min_valid_events_fresh: int = 3,
        max_freshness_lag_sec: float = 120.0,
    ) -> None:
        self._store = store
        self._engine = WelfordSupplyEncoderEngine(
            store=store,
            default_eps=default_eps,
            min_valid_events_fresh=min_valid_events_fresh,
            max_freshness_lag_sec=max_freshness_lag_sec,
        )

    def encode_from_gate(
        self,
        gate_result: WatermarkGateBatchResult,
        version: TransformVersionSpec,
        target_zones: Sequence[str] = (),
        zone_to_district: dict[str, str] | None = None,
        use_cache: bool = True,
    ) -> ZoneEncodingBatchResult:
        """Encode only VALID gated events into zone rolling feature snapshots bound to version fingerprint."""
        return self._engine.encode_zones(
            valid_events=gate_result.valid_events,
            target_zones=target_zones,
            zone_to_district=zone_to_district or {},
            window=gate_result.window,
            version=version,
            use_cache=use_cache,
        )

    def encode_zone_events(
        self,
        zone_id: str,
        district_id: str,
        valid_events: Sequence[TripTelemetryEvent],
        window: WindowSpec,
        version: TransformVersionSpec,
        use_cache: bool = True,
    ) -> ZoneFeatureSnapshot:
        """Encode a single zone's events directly."""
        return self._engine.encode_zone(
            zone_id=zone_id,
            district_id=district_id,
            valid_events=valid_events,
            window=window,
            version=version,
            use_cache=use_cache,
        )

    def compute_scalar_welford(self, values: Sequence[float], eps: float = 1e-6) -> WelfordStats:
        """Expose direct single-pass Welford mean/variance computation for unit audit."""
        return self._engine.welford_accumulate(values, eps=eps)

    def normalize_matrix(
        self,
        matrix: Sequence[Sequence[float]],
        eps: float = 1e-6,
        clip_zscore: float = 5.0,
    ) -> tuple[list[WelfordStats], tuple[float, ...], tuple[float, ...]]:
        """Normalize a 2D feature matrix using Welford statistics with finite sensitivity output."""
        return self._engine.normalize_vector_welford(matrix, eps=eps, clip_zscore=clip_zscore)
