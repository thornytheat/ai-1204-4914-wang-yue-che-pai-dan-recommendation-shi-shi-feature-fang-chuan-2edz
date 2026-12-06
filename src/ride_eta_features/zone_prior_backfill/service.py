"""Public facade service for hierarchical prior backfill, temperature calibration, and OOD rejection."""

from __future__ import annotations

from typing import Any, Sequence

from ride_eta_features.rolling_supply_encoder.contracts import (
    ZoneEncodingBatchResult,
    ZoneFeatureSnapshot,
)
from ride_eta_features.zone_prior_backfill.contracts import (
    BackfillBatchResult,
    CalibrationSummary,
    PriorTable,
    ResolvedZoneFeature,
)
from ride_eta_features.zone_prior_backfill.prior_calibrator import PriorCalibratorEngine


class ZonePriorBackfillService:
    """Public service resolving timed-out, sparse, and OOD zones using hierarchical priors."""

    def __init__(self, policy_section: dict[str, Any] | None = None) -> None:
        cfg = policy_section or {}
        speed_b = cfg.get("ood_speed_kmh_bounds", [1.5, 130.0])
        eta_b = cfg.get("ood_pickup_eta_bounds", [15.0, 3600.0])
        surge_b = cfg.get("ood_surge_bounds", [0.5, 6.0])
        self._engine = PriorCalibratorEngine(
            temperature_init=float(cfg.get("temperature_init", 1.65)),
            temperature_min=float(cfg.get("temperature_min", 0.25)),
            temperature_max=float(cfg.get("temperature_max", 8.0)),
            ood_mahalanobis_threshold=float(cfg.get("ood_mahalanobis_threshold", 4.5)),
            speed_bounds=(float(speed_b[0]), float(speed_b[1])),
            pickup_eta_bounds=(float(eta_b[0]), float(eta_b[1])),
            surge_bounds=(float(surge_b[0]), float(surge_b[1])),
            min_calibrated_confidence=float(cfg.get("min_calibrated_confidence", 0.55)),
        )

    def resolve_from_encoding(
        self,
        encoding_result: ZoneEncodingBatchResult,
        priors: PriorTable | dict[str, Any],
    ) -> BackfillBatchResult:
        """Resolve all encoded zone snapshots against the 3-tier prior catalog and OOD gate."""
        prior_table = priors if isinstance(priors, PriorTable) else PriorTable.from_dict(priors)
        return self._engine.resolve_batch(encoding_result.snapshots, prior_table)

    def resolve_single_zone(
        self,
        snapshot: ZoneFeatureSnapshot,
        priors: PriorTable | dict[str, Any],
        temperature: float | None = None,
    ) -> ResolvedZoneFeature:
        """Resolve one zone snapshot with optional explicit calibration temperature."""
        prior_table = priors if isinstance(priors, PriorTable) else PriorTable.from_dict(priors)
        temp = (
            self._engine.fit_temperature(prior_table.calibration_validation_pairs).fitted_temperature
            if temperature is None
            else float(temperature)
        )
        return self._engine.resolve_zone(snapshot, prior_table, temperature=temp)

    def calibrate_temperature(self, validation_pairs: Sequence[tuple[float, int]]) -> CalibrationSummary:
        """Fit optimal temperature scalar on validation (raw_logit, label) pairs."""
        return self._engine.fit_temperature(validation_pairs)

    def screen_ood(
        self,
        feature_vector: Sequence[float],
        zone_id: str,
        district_id: str,
        priors: PriorTable | dict[str, Any],
    ) -> dict[str, Any]:
        """Run standalone OOD distance and physical-bound audit against the selected prior."""
        prior_table = priors if isinstance(priors, PriorTable) else PriorTable.from_dict(priors)
        tier, source_key, prior_vec = self._engine.select_prior(zone_id, district_id, prior_table)
        distance, is_ood, reason = self._engine.evaluate_ood(feature_vector, prior_vec)
        return {
            "zone_id": zone_id,
            "prior_tier": tier.value,
            "prior_source_key": source_key,
            "ood_distance": distance,
            "ood_rejected": is_ood,
            "ood_reason": reason,
        }
