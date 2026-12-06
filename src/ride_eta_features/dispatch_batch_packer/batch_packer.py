"""Batch-invariant dynamic padding and masked trajectory pooling engine."""

from __future__ import annotations

import math
from typing import Sequence

from ride_eta_features.core.watermark_wal_db import canonical_digest
from ride_eta_features.dispatch_batch_packer.contracts import (
    BatchInvarianceAudit,
    DispatchFeatureBatch,
    DispatchFeatureRequest,
    PackedDispatchItem,
)
from ride_eta_features.zone_prior_backfill.contracts import ResolvedZoneFeature


class BatchPackerEngine:
    """Packs variable-length trajectory sequences with strict per-sample masked statistics."""

    def __init__(
        self,
        pad_value: float = 0.0,
        max_seq_len: int = 16,
        invariance_atol: float = 1e-6,
        scoring_weights: Sequence[float] = (0.28, -0.22, -0.31, 0.19, 0.14),
    ) -> None:
        if len(scoring_weights) != 5:
            raise ValueError("scoring_weights must have exactly 5 entries.")
        self._pad_value = float(pad_value)
        self._max_seq_len = max(1, int(max_seq_len))
        self._invariance_atol = float(invariance_atol)
        self._weights = tuple(float(w) for w in scoring_weights)

    @staticmethod
    def _normalize_step_locked(
        step: Sequence[float],
        ref_means: Sequence[float],
        ref_stds: Sequence[float],
    ) -> tuple[float, ...]:
        """Normalize a single step strictly using locked zone reference statistics (no batch leakage)."""
        out: list[float] = []
        for x, mu, sigma in zip(step, ref_means, ref_stds):
            denom = max(1e-3, abs(float(sigma)))
            z = (float(x) - float(mu)) / denom
            out.append(max(-6.0, min(6.0, z)))
        return tuple(out)

    def _masked_attention_pool(
        self,
        padded_steps: Sequence[Sequence[float]],
        valid_mask: Sequence[int],
    ) -> tuple[float, ...]:
        """Pool variable-length sequence using strictly masked softmax over valid positions only."""
        dim = len(self._weights)
        valid_indices = [idx for idx, m in enumerate(valid_mask) if m == 1]
        if not valid_indices:
            return tuple(0.0 for _ in range(dim))

        # Compute unnormalized attention logit exclusively for valid positions; ignore padding entirely.
        logits: list[float] = []
        for idx in valid_indices:
            step = padded_steps[idx]
            # Recency bias plus dot product with scoring weights.
            dot = sum(step[j] * self._weights[j] for j in range(dim))
            recency = 0.15 * (idx / max(1, len(valid_indices)))
            logits.append(dot + recency)

        max_logit = max(logits)
        exp_vals = [math.exp(val - max_logit) for val in logits]
        denom = sum(exp_vals)
        weights = [v / denom for v in exp_vals]

        pooled = [0.0] * dim
        for w, idx in zip(weights, valid_indices):
            step = padded_steps[idx]
            for j in range(dim):
                pooled[j] += w * step[j]
        return tuple(round(val, 8) for val in pooled)

    def _pack_single_item(
        self,
        request: DispatchFeatureRequest,
        origin_zone: ResolvedZoneFeature,
        target_zone: ResolvedZoneFeature | None,
        padded_len: int,
    ) -> PackedDispatchItem:
        """Pack one request to target padded_len without referencing any peer request in the batch."""
        truncated = request.trajectory_steps[-self._max_seq_len:]
        eff_len = min(len(truncated), padded_len)
        active_steps = truncated[:eff_len]

        ref_means = origin_zone.reference_means
        ref_stds = origin_zone.reference_stds
        dim = len(ref_means)

        norm_steps: list[tuple[float, ...]] = [
            tuple(round(v, 8) for v in self._normalize_step_locked(step, ref_means, ref_stds))
            for step in active_steps
        ]
        mask: list[int] = [1] * eff_len
        pad_row = tuple(self._pad_value for _ in range(dim))
        while len(norm_steps) < padded_len:
            norm_steps.append(pad_row)
            mask.append(0)

        pooled = self._masked_attention_pool(norm_steps, mask)
        zone_norm = self._normalize_step_locked(origin_zone.feature_vector, ref_means, ref_stds)
        if target_zone is not None:
            target_norm = self._normalize_step_locked(
                target_zone.feature_vector,
                target_zone.reference_means,
                target_zone.reference_stds,
            )
        else:
            target_norm = tuple(0.0 for _ in range(dim))

        # Fused vector: [5 pooled traj] + [5 origin zone norm] + [5 target zone norm] + [detour, cal_conf, ood_flag]
        detour_scaled = round(math.log1p(max(0.0, request.route_detour_km)), 8)
        ood_flag = 1.0 if origin_zone.ood_rejected else 0.0
        fused = (
            *pooled,
            *(round(v, 8) for v in zone_norm),
            *(round(v, 8) for v in target_norm),
            detour_scaled,
            round(origin_zone.calibrated_confidence, 8),
            ood_flag,
        )

        # Deterministic linear + logistic dispatch suitability score invariant to padding length.
        traj_term = sum(pooled[j] * self._weights[j] for j in range(dim))
        zone_term = 0.65 * sum(zone_norm[j] * self._weights[j] for j in range(dim))
        target_term = 0.35 * sum(target_norm[j] * self._weights[j] for j in range(dim))
        detour_penalty = -0.25 * detour_scaled
        ood_penalty = -1.25 * ood_flag
        raw_score = traj_term + zone_term + target_term + detour_penalty + ood_penalty + (
            0.5 * (origin_zone.calibrated_confidence - 0.5)
        )
        if raw_score >= 0.0:
            prob_score = 1.0 / (1.0 + math.exp(-raw_score))
        else:
            ez = math.exp(raw_score)
            prob_score = ez / (1.0 + ez)

        return PackedDispatchItem(
            request_id=request.request_id,
            driver_id=request.driver_id,
            zone_id=request.zone_id,
            target_zone_id=request.target_zone_id,
            zone_tier=origin_zone.tier.value,
            ood_rejected=origin_zone.ood_rejected,
            seq_len=eff_len,
            padded_len=padded_len,
            valid_mask=tuple(mask),
            padded_steps=tuple(norm_steps),
            pooled_trajectory=pooled,
            fused_feature_vector=fused,
            dispatch_score=round(prob_score, 8),
        )

    def pack_batch(
        self,
        batch_id: str,
        requests: Sequence[DispatchFeatureRequest],
        resolved_zones: dict[str, ResolvedZoneFeature],
        explicit_padded_len: int | None = None,
    ) -> DispatchFeatureBatch:
        """Dynamically pad and pack a batch of dispatch requests with strict batch invariance."""
        if not requests:
            return DispatchFeatureBatch(
                batch_id=batch_id,
                version_id="empty",
                config_fingerprint="empty",
                batch_size=0,
                padded_seq_len=0,
                feature_dim=18,
                items=(),
                batch_checksum=canonical_digest({"batch_id": batch_id, "items": []}),
            )

        observed_max = max(min(len(r.trajectory_steps), self._max_seq_len) for r in requests)
        target_pad = max(1, observed_max)
        if explicit_padded_len is not None:
            target_pad = max(target_pad, min(self._max_seq_len, int(explicit_padded_len)))

        packed_items: list[PackedDispatchItem] = []
        version_id = ""
        config_fp = ""
        for req in requests:
            if req.zone_id not in resolved_zones:
                raise KeyError(f"Zone feature missing for dispatch request {req.request_id}: {req.zone_id}")
            origin_feat = resolved_zones[req.zone_id]
            target_feat = resolved_zones.get(req.target_zone_id)
            if not version_id:
                version_id = origin_feat.version_id
                config_fp = origin_feat.config_fingerprint
            packed_items.append(
                self._pack_single_item(
                    request=req,
                    origin_zone=origin_feat,
                    target_zone=target_feat,
                    padded_len=target_pad,
                )
            )

        checksum = canonical_digest(
            {
                "version_id": version_id,
                "config_fingerprint": config_fp,
                "items": [
                    {
                        "request_id": item.request_id,
                        "fused_feature_vector": list(item.fused_feature_vector),
                        "dispatch_score": item.dispatch_score,
                    }
                    for item in packed_items
                ],
            }
        )
        return DispatchFeatureBatch(
            batch_id=batch_id,
            version_id=version_id,
            config_fingerprint=config_fp,
            batch_size=len(packed_items),
            padded_seq_len=target_pad,
            feature_dim=len(packed_items[0].fused_feature_vector),
            items=tuple(packed_items),
            batch_checksum=checksum,
        )

    def audit_batch_invariance(
        self,
        batch_id: str,
        requests: Sequence[DispatchFeatureRequest],
        resolved_zones: dict[str, ResolvedZoneFeature],
    ) -> BatchInvarianceAudit:
        """Verify batch=1 individual packing matches full mixed-length dynamic padded batch."""
        full_batch = self.pack_batch(batch_id, requests, resolved_zones)
        max_vec_diff = 0.0
        max_score_diff = 0.0
        per_req: dict[str, float] = {}

        for req, batch_item in zip(requests, full_batch.items):
            single_batch = self.pack_batch(f"{batch_id}_solo_{req.request_id}", [req], resolved_zones)
            solo_item = single_batch.items[0]
            vec_diff = max(
                (abs(a - b) for a, b in zip(solo_item.fused_feature_vector, batch_item.fused_feature_vector)),
                default=0.0,
            )
            score_diff = abs(solo_item.dispatch_score - batch_item.dispatch_score)
            item_max = max(vec_diff, score_diff)
            per_req[req.request_id] = item_max
            if vec_diff > max_vec_diff:
                max_vec_diff = vec_diff
            if score_diff > max_score_diff:
                max_score_diff = score_diff

        passed = (max_vec_diff <= self._invariance_atol) and (max_score_diff <= self._invariance_atol)
        return BatchInvarianceAudit(
            batch_size=full_batch.batch_size,
            padded_seq_len=full_batch.padded_seq_len,
            atol=self._invariance_atol,
            max_vector_abs_diff=max_vec_diff,
            max_score_abs_diff=max_score_diff,
            passed=passed,
            per_request_diffs=per_req,
        )
