"""Temperature scaling confidence calibrator, OOD Mahalanobis detector, and multi-tier prior engine."""

from __future__ import annotations

import math
from typing import Sequence

from ride_eta_features.rolling_supply_encoder.contracts import (
    ZoneFeatureSnapshot,
    ZoneFreshnessStatus,
)
from ride_eta_features.zone_prior_backfill.contracts import (
    BackfillBatchResult,
    BackfillTier,
    CalibrationSummary,
    PriorTable,
    PriorVector,
    ResolvedZoneFeature,
)


class PriorCalibratorEngine:
    """Performs hierarchical prior backfill, temperature calibration, and OOD rejection."""

    def __init__(
        self,
        temperature_init: float = 1.65,
        temperature_min: float = 0.25,
        temperature_max: float = 8.0,
        ood_mahalanobis_threshold: float = 4.5,
        speed_bounds: tuple[float, float] = (1.5, 130.0),
        pickup_eta_bounds: tuple[float, float] = (15.0, 3600.0),
        surge_bounds: tuple[float, float] = (0.5, 6.0),
        min_calibrated_confidence: float = 0.55,
    ) -> None:
        self._temperature_init = float(temperature_init)
        self._temperature_min = float(temperature_min)
        self._temperature_max = float(temperature_max)
        self._ood_threshold = float(ood_mahalanobis_threshold)
        self._speed_bounds = (float(speed_bounds[0]), float(speed_bounds[1]))
        self._pickup_eta_bounds = (float(pickup_eta_bounds[0]), float(pickup_eta_bounds[1]))
        self._surge_bounds = (float(surge_bounds[0]), float(surge_bounds[1]))
        self._min_calibrated_confidence = float(min_calibrated_confidence)

    @staticmethod
    def stable_sigmoid(logit: float) -> float:
        """Overflow-safe logistic sigmoid."""
        if logit >= 0.0:
            z = math.exp(-logit)
            return 1.0 / (1.0 + z)
        z = math.exp(logit)
        return z / (1.0 + z)

    @classmethod
    def binary_nll(cls, pairs: Sequence[tuple[float, int]], temperature: float) -> float:
        """Compute binary negative log-likelihood for temperature-scaled logits."""
        if not pairs:
            return 0.0
        eps = 1e-12
        total = 0.0
        inv_t = 1.0 / max(1e-6, float(temperature))
        for logit, label in pairs:
            prob = cls.stable_sigmoid(float(logit) * inv_t)
            prob = min(1.0 - eps, max(eps, prob))
            total += -(math.log(prob) if label > 0 else math.log(1.0 - prob))
        return total / len(pairs)

    @classmethod
    def expected_calibration_error(
        cls,
        pairs: Sequence[tuple[float, int]],
        temperature: float = 1.0,
        num_bins: int = 5,
    ) -> float:
        """Compute Expected Calibration Error (ECE) over probability confidence bins."""
        if not pairs:
            return 0.0
        inv_t = 1.0 / max(1e-6, float(temperature))
        bins: list[list[tuple[float, int]]] = [[] for _ in range(num_bins)]
        for logit, label in pairs:
            prob = cls.stable_sigmoid(float(logit) * inv_t)
            idx = min(num_bins - 1, int(prob * num_bins))
            bins[idx].append((prob, 1 if label > 0 else 0))

        n = len(pairs)
        ece = 0.0
        for bucket in bins:
            if not bucket:
                continue
            avg_conf = sum(p for p, _ in bucket) / len(bucket)
            avg_acc = sum(y for _, y in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_conf - avg_acc)
        return round(ece, 6)

    def fit_temperature(self, pairs: Sequence[tuple[float, int]]) -> CalibrationSummary:
        """Fit temperature T > 0 by grid + local refinement minimizing validation NLL."""
        if not pairs:
            return CalibrationSummary(
                fitted_temperature=self._temperature_init,
                uncalibrated_ece=0.0,
                calibrated_ece=0.0,
                uncalibrated_nll=0.0,
                calibrated_nll=0.0,
                validation_size=0,
            )

        best_t = self._temperature_init
        best_nll = self.binary_nll(pairs, best_t)
        steps = 80
        span = self._temperature_max - self._temperature_min
        for i in range(steps + 1):
            cand = self._temperature_min + (span * i / steps)
            nll = self.binary_nll(pairs, cand)
            if nll < best_nll:
                best_nll = nll
                best_t = cand

        # Fine golden-interval local search around coarse grid minimum.
        lo = max(self._temperature_min, best_t - (span / steps))
        hi = min(self._temperature_max, best_t + (span / steps))
        for _ in range(25):
            mid1 = lo + (hi - lo) / 3.0
            mid2 = hi - (hi - lo) / 3.0
            if self.binary_nll(pairs, mid1) < self.binary_nll(pairs, mid2):
                hi = mid2
            else:
                lo = mid1
        best_t = round((lo + hi) / 2.0, 6)

        return CalibrationSummary(
            fitted_temperature=best_t,
            uncalibrated_ece=self.expected_calibration_error(pairs, temperature=1.0),
            calibrated_ece=self.expected_calibration_error(pairs, temperature=best_t),
            uncalibrated_nll=round(self.binary_nll(pairs, temperature=1.0), 6),
            calibrated_nll=round(self.binary_nll(pairs, temperature=best_t), 6),
            validation_size=len(pairs),
        )

    @staticmethod
    def select_prior(zone_id: str, district_id: str, priors: PriorTable) -> tuple[BackfillTier, str, PriorVector]:
        """Walk the 3-tier prior hierarchy: zone_timeslot -> district -> city_global."""
        if zone_id in priors.zone_priors:
            return BackfillTier.ZONE_TIMESLOT_PRIOR, f"zone:{zone_id}", priors.zone_priors[zone_id]
        resolved_district = district_id if district_id in priors.district_priors else priors.zone_to_district.get(zone_id, "")
        if resolved_district and resolved_district in priors.district_priors:
            return (
                BackfillTier.DISTRICT_PRIOR,
                f"district:{resolved_district}",
                priors.district_priors[resolved_district],
            )
        return BackfillTier.CITY_GLOBAL_PRIOR, "city:global", priors.city_global_prior

    def evaluate_ood(
        self,
        vector: Sequence[float],
        reference: PriorVector,
    ) -> tuple[float, bool, str]:
        """Compute diagonal Mahalanobis distance and physical road bounds to detect OOD anomalies."""
        means = reference.mean_tuple()
        stds = reference.std_vector
        sq_sum = 0.0
        for x, mu, sigma in zip(vector, means, stds):
            safe_sigma = max(1e-3, abs(float(sigma)))
            z = (float(x) - float(mu)) / safe_sigma
            sq_sum += z * z
        distance = round(math.sqrt(sq_sum / len(means)), 6)

        surge, _wait, eta, _gap, speed = (float(v) for v in vector)
        violations: list[str] = []
        if not (self._surge_bounds[0] <= surge <= self._surge_bounds[1]):
            violations.append("SURGE_OUT_OF_BOUNDS")
        if not (self._pickup_eta_bounds[0] <= eta <= self._pickup_eta_bounds[1]):
            violations.append("ETA_OUT_OF_BOUNDS")
        if not (self._speed_bounds[0] <= speed <= self._speed_bounds[1]):
            violations.append("SPEED_OUT_OF_BOUNDS")

        dist_exceeded = distance > self._ood_threshold
        if dist_exceeded and violations:
            return distance, True, f"OOD_MAHALANOBIS_AND_{'+'.join(violations)}"
        if dist_exceeded:
            return distance, True, "OOD_MAHALANOBIS_THRESHOLD_EXCEEDED"
        if violations:
            return distance, True, f"OOD_PHYSICAL_BOUNDS_{'+'.join(violations)}"
        return distance, False, "IN_DISTRIBUTION"

    def resolve_zone(
        self,
        snapshot: ZoneFeatureSnapshot,
        priors: PriorTable,
        temperature: float,
    ) -> ResolvedZoneFeature:
        """Resolve final dispatch feature vector via prior fallback, OOD rejection, and temperature calibration."""
        fallback_tier, prior_key, prior_vec = self.select_prior(
            snapshot.zone_id, snapshot.district_id, priors
        )
        prior_means = prior_vec.mean_tuple()
        prior_stds = prior_vec.std_vector

        if snapshot.freshness_status is ZoneFreshnessStatus.TIMED_OUT_EMPTY or snapshot.valid_event_count == 0:
            raw_logit = 0.75 if fallback_tier is BackfillTier.ZONE_TIMESLOT_PRIOR else 0.45
            raw_conf = round(self.stable_sigmoid(raw_logit), 6)
            cal_conf = round(self.stable_sigmoid(raw_logit / max(1e-6, temperature)), 6)
            return ResolvedZoneFeature(
                zone_id=snapshot.zone_id,
                district_id=snapshot.district_id,
                version_id=snapshot.version_id,
                config_fingerprint=snapshot.config_fingerprint,
                tier=fallback_tier,
                prior_source_key=prior_key,
                feature_vector=prior_means,
                reference_means=prior_means,
                reference_stds=prior_stds,
                raw_confidence=raw_conf,
                calibrated_confidence=cal_conf,
                ood_distance=0.0,
                ood_rejected=False,
                ood_reason="TIMED_OUT_PRIOR_BACKFILL",
                valid_event_count=0,
            )

        live_vec = tuple(float(v) for v in snapshot.raw_means)
        ood_dist, is_ood, ood_reason = self.evaluate_ood(live_vec, prior_vec)

        # Uncalibrated logit rewards event count, but OOD distance strictly penalizes calibrated confidence.
        base_logit = 1.15 + 0.35 * min(snapshot.valid_event_count, 5) - 0.15 * ood_dist
        raw_conf = round(self.stable_sigmoid(base_logit), 6)
        if is_ood:
            # OOD rejection clamps calibrated confidence well below pass-through threshold and uses safe prior.
            ood_logit = -1.2 - 0.25 * min(ood_dist, 20.0)
            cal_conf = round(self.stable_sigmoid(ood_logit / max(1e-6, temperature)), 6)
            return ResolvedZoneFeature(
                zone_id=snapshot.zone_id,
                district_id=snapshot.district_id,
                version_id=snapshot.version_id,
                config_fingerprint=snapshot.config_fingerprint,
                tier=BackfillTier.OOD_REJECTED_FALLBACK,
                prior_source_key=prior_key,
                feature_vector=prior_means,
                reference_means=prior_means,
                reference_stds=prior_stds,
                raw_confidence=raw_conf,
                calibrated_confidence=cal_conf,
                ood_distance=ood_dist,
                ood_rejected=True,
                ood_reason=ood_reason,
                valid_event_count=snapshot.valid_event_count,
            )

        cal_conf = round(self.stable_sigmoid(base_logit / max(1e-6, temperature)), 6)
        if snapshot.freshness_status is ZoneFreshnessStatus.FRESH and cal_conf >= self._min_calibrated_confidence:
            return ResolvedZoneFeature(
                zone_id=snapshot.zone_id,
                district_id=snapshot.district_id,
                version_id=snapshot.version_id,
                config_fingerprint=snapshot.config_fingerprint,
                tier=BackfillTier.LIVE_FRESH,
                prior_source_key="live_window",
                feature_vector=tuple(round(v, 6) for v in live_vec),
                reference_means=prior_means,
                reference_stds=prior_stds,
                raw_confidence=raw_conf,
                calibrated_confidence=cal_conf,
                ood_distance=ood_dist,
                ood_rejected=False,
                ood_reason=ood_reason,
                valid_event_count=snapshot.valid_event_count,
            )

        # Sparse or low-confidence live snapshot: shrink live mean toward historical prior.
        alpha = min(0.7, snapshot.valid_event_count / (snapshot.valid_event_count + 3.0))
        blended = tuple(
            round(alpha * lv + (1.0 - alpha) * pv, 6)
            for lv, pv in zip(live_vec, prior_means)
        )
        return ResolvedZoneFeature(
            zone_id=snapshot.zone_id,
            district_id=snapshot.district_id,
            version_id=snapshot.version_id,
            config_fingerprint=snapshot.config_fingerprint,
            tier=BackfillTier.BLENDED_SPARSE_ZONE,
            prior_source_key=prior_key,
            feature_vector=blended,
            reference_means=prior_means,
            reference_stds=prior_stds,
            raw_confidence=raw_conf,
            calibrated_confidence=cal_conf,
            ood_distance=ood_dist,
            ood_rejected=False,
            ood_reason="SPARSE_PRIOR_SHRINKAGE",
            valid_event_count=snapshot.valid_event_count,
        )

    def resolve_batch(
        self,
        snapshots: dict[str, ZoneFeatureSnapshot],
        priors: PriorTable,
    ) -> BackfillBatchResult:
        """Fit temperature calibration on validation pairs and resolve all zones."""
        calibration = self.fit_temperature(priors.calibration_validation_pairs)
        resolved: dict[str, ResolvedZoneFeature] = {}
        live_cnt = 0
        backfill_cnt = 0
        ood_cnt = 0
        for zid in sorted(snapshots):
            item = self.resolve_zone(snapshots[zid], priors, temperature=calibration.fitted_temperature)
            resolved[zid] = item
            if item.tier is BackfillTier.LIVE_FRESH:
                live_cnt += 1
            else:
                backfill_cnt += 1
            if item.ood_rejected:
                ood_cnt += 1

        return BackfillBatchResult(
            calibration=calibration,
            resolved_zones=resolved,
            live_zone_count=live_cnt,
            backfilled_zone_count=backfill_cnt,
            ood_rejected_count=ood_cnt,
        )
