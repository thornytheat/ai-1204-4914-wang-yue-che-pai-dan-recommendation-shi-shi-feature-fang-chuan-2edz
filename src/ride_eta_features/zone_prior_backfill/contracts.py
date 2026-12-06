"""Data contracts for hierarchical zone prior tables, temperature calibration, and OOD rejection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class BackfillTier(str, Enum):
    """Resolution source for a zone's final dispatch supply feature vector."""

    LIVE_FRESH = "LIVE_FRESH"
    BLENDED_SPARSE_ZONE = "BLENDED_SPARSE_ZONE"
    ZONE_TIMESLOT_PRIOR = "ZONE_TIMESLOT_PRIOR"
    DISTRICT_PRIOR = "DISTRICT_PRIOR"
    CITY_GLOBAL_PRIOR = "CITY_GLOBAL_PRIOR"
    OOD_REJECTED_FALLBACK = "OOD_REJECTED_FALLBACK"


@dataclass(frozen=True)
class PriorVector:
    """Historical mean and standard deviation profile for one geographic granularity."""

    surge_ratio: float
    driver_wait_sec: float
    pickup_eta_sec: float
    supply_demand_gap: float
    cruising_speed_kmh: float
    std_vector: tuple[float, float, float, float, float]
    sample_count: int

    def mean_tuple(self) -> tuple[float, float, float, float, float]:
        return (
            float(self.surge_ratio),
            float(self.driver_wait_sec),
            float(self.pickup_eta_sec),
            float(self.supply_demand_gap),
            float(self.cruising_speed_kmh),
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PriorVector":
        stds = tuple(float(v) for v in raw["std_vector"])
        if len(stds) != 5:
            raise ValueError("PriorVector std_vector must have exactly 5 feature dimensions.")
        return cls(
            surge_ratio=float(raw["surge_ratio"]),
            driver_wait_sec=float(raw["driver_wait_sec"]),
            pickup_eta_sec=float(raw["pickup_eta_sec"]),
            supply_demand_gap=float(raw["supply_demand_gap"]),
            cruising_speed_kmh=float(raw["cruising_speed_kmh"]),
            std_vector=stds,
            sample_count=int(raw.get("sample_count", 1)),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["std_vector"] = list(self.std_vector)
        return payload


@dataclass(frozen=True)
class PriorTable:
    """Three-tier hierarchical prior catalog (zone -> district -> city global)."""

    timeslot: str
    zone_to_district: dict[str, str]
    zone_priors: dict[str, PriorVector]
    district_priors: dict[str, PriorVector]
    city_global_prior: PriorVector
    calibration_validation_pairs: tuple[tuple[float, int], ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PriorTable":
        val_pairs = tuple(
            (float(item["raw_logit"]), int(item["label"]))
            for item in (raw.get("calibration_validation_pairs") or ())
        )
        return cls(
            timeslot=str(raw.get("timeslot", "default")),
            zone_to_district={str(k): str(v) for k, v in (raw.get("zone_to_district") or {}).items()},
            zone_priors={
                str(k): PriorVector.from_dict(v)
                for k, v in (raw.get("zone_priors") or {}).items()
            },
            district_priors={
                str(k): PriorVector.from_dict(v)
                for k, v in (raw.get("district_priors") or {}).items()
            },
            city_global_prior=PriorVector.from_dict(raw["city_global_prior"]),
            calibration_validation_pairs=val_pairs,
        )


@dataclass(frozen=True)
class CalibrationSummary:
    """Temperature scaling calibration diagnostics comparing uncalibrated vs calibrated ECE/NLL."""

    fitted_temperature: float
    uncalibrated_ece: float
    calibrated_ece: float
    uncalibrated_nll: float
    calibrated_nll: float
    validation_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResolvedZoneFeature:
    """Final dispatch-ready zone feature vector after backfill, calibration, and OOD screening."""

    zone_id: str
    district_id: str
    version_id: str
    config_fingerprint: str
    tier: BackfillTier
    prior_source_key: str
    feature_vector: tuple[float, float, float, float, float]
    reference_means: tuple[float, float, float, float, float]
    reference_stds: tuple[float, float, float, float, float]
    raw_confidence: float
    calibrated_confidence: float
    ood_distance: float
    ood_rejected: bool
    ood_reason: str
    valid_event_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "district_id": self.district_id,
            "version_id": self.version_id,
            "config_fingerprint": self.config_fingerprint,
            "tier": self.tier.value,
            "prior_source_key": self.prior_source_key,
            "feature_vector": list(self.feature_vector),
            "reference_means": list(self.reference_means),
            "reference_stds": list(self.reference_stds),
            "raw_confidence": self.raw_confidence,
            "calibrated_confidence": self.calibrated_confidence,
            "ood_distance": self.ood_distance,
            "ood_rejected": self.ood_rejected,
            "ood_reason": self.ood_reason,
            "valid_event_count": self.valid_event_count,
        }


@dataclass(frozen=True)
class BackfillBatchResult:
    """Resolved zone feature map plus aggregate backfill and OOD rejection counts."""

    calibration: CalibrationSummary
    resolved_zones: dict[str, ResolvedZoneFeature] = field(default_factory=dict)
    live_zone_count: int = 0
    backfilled_zone_count: int = 0
    ood_rejected_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration": self.calibration.to_dict(),
            "live_zone_count": self.live_zone_count,
            "backfilled_zone_count": self.backfilled_zone_count,
            "ood_rejected_count": self.ood_rejected_count,
            "resolved_zones": {z: r.to_dict() for z, r in sorted(self.resolved_zones.items())},
        }
