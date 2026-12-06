"""Public facade service exposing two-adjacent-batch dispatch slot arbitration."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ride_eta_features.dispatch_roster_arbiter.arbiter import DispatchRosterArbiterEngine
from ride_eta_features.dispatch_roster_arbiter.contracts import (
    BatchSubmissionResult,
    BatchTransitionResult,
    BatchView,
    ClaimDecision,
    DriverClaim,
    PublishedRoster,
    RosterPlan,
    RosterPublishResult,
)

class DispatchRosterArbiterService:
    """Adjudicates driver ownership across adjacent dispatch batches and freezes published rosters."""

    def __init__(self, policy_section: dict[str, Any] | None = None, clock: Any | None = None) -> None:
        cfg = policy_section or {}
        self._max_batches = max(2, int(cfg.get("max_adjacent_batches", 2)))
        self._engine = DispatchRosterArbiterEngine(clock=clock)

    @property
    def engine(self) -> DispatchRosterArbiterEngine:
        return self._engine

    @staticmethod
    def claims_from_packed_batch(packed_batch: Any) -> list[DriverClaim]:
        """Derive candidate driver claims from an already packed dispatch batch.

        Accepts a ``DispatchFeatureBatch`` dataclass or its ``to_dict()`` form so the
        arbiter reads the same existing packing entry rather than inventing a new one.
        """
        items = (
            getattr(packed_batch, "items", None)
            if not isinstance(packed_batch, Mapping)
            else packed_batch.get("items")
        )
        if items is None:
            raise ValueError("Packed dispatch batch does not expose items.")
        claims: list[DriverClaim] = []
        for item in items:
            if isinstance(item, Mapping):
                driver_id = item.get("driver_id")
                request_id = item.get("request_id", "")
                score = item.get("dispatch_score", 0.0)
            else:
                driver_id = getattr(item, "driver_id", None)
                request_id = getattr(item, "request_id", "")
                score = getattr(item, "dispatch_score", 0.0)
            if driver_id is None:
                raise ValueError("Packed dispatch item is missing driver_id.")
            claims.append(
                DriverClaim(
                    driver_id=str(driver_id),
                    request_id=str(request_id),
                    dispatch_score=float(score),
                )
            )
        return claims

    def submit(
        self,
        batch_id: str,
        claims: Sequence[DriverClaim | Mapping[str, Any]] | Any,
        submission_seq: int | None = None,
    ) -> BatchSubmissionResult:
        """Submit or retry one batch's candidate drivers."""
        if isinstance(claims, (str, bytes)) or not isinstance(claims, Sequence):
            # Treat a packed batch object/dict as the claim source.
            claims = self.claims_from_packed_batch(claims)
        return self._engine.submit_batch(batch_id, claims, submission_seq=submission_seq)

    def submit_packed_batch(
        self,
        batch_id: str,
        packed_batch: Any,
        submission_seq: int | None = None,
    ) -> BatchSubmissionResult:
        """Submit a batch straight from the existing packed dispatch entry."""
        return self._engine.submit_batch(
            batch_id,
            self.claims_from_packed_batch(packed_batch),
            submission_seq=submission_seq,
        )

    def mark_in_flight(self, batch_id: str) -> BatchTransitionResult:
        return self._engine.mark_in_flight(batch_id)

    def confirm(self, batch_id: str) -> BatchTransitionResult:
        return self._engine.confirm_batch(batch_id)

    def fail(self, batch_id: str, reason: str = "BATCH_FAILED") -> BatchTransitionResult:
        return self._engine.fail_batch(batch_id, reason=reason)

    def withdraw(self, batch_id: str, reason: str = "BATCH_WITHDRAWN") -> BatchTransitionResult:
        return self._engine.withdraw_batch(batch_id, reason=reason)

    def publish(self, batch_id: str | None = None, roster_id: str | None = None) -> RosterPublishResult:
        """Publish one batch's roster, or the whole current plan when batch_id is None."""
        return self._engine.publish_roster(batch_id, roster_id=roster_id)

    def plan(self) -> RosterPlan:
        return self._engine.roster_plan()

    def batch(self, batch_id: str) -> BatchView | None:
        return self._engine.get_batch(batch_id)

    def batches(self) -> list[BatchView]:
        return self._engine.list_batches()

    def rosters(self) -> list[PublishedRoster]:
        return self._engine.list_published_rosters()

    def owner_of(self, driver_id: str) -> str | None:
        return self._engine.owner_of(driver_id)

    def published_owner_of(self, driver_id: str) -> str | None:
        return self._engine.published_owner_of(driver_id)

    def snapshot(self) -> dict[str, Any]:
        """Durable copy of the slot ledger, suitable for JSON/SQLite persistence."""
        return self._engine.snapshot()

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        """Reload a snapshot produced by ``snapshot`` (e.g. after a process restart)."""
        self._engine.restore(snapshot)

    def decisions_to_dicts(self, decisions: Sequence[ClaimDecision]) -> list[dict[str, Any]]:
        return [decision.to_dict() for decision in decisions]
