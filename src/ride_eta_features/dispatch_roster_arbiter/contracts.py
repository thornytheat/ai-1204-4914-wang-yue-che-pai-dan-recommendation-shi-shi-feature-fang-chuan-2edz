"""Data contracts for two-adjacent-batch dispatch slot arbitration and immutable roster publication."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class BatchState(str, Enum):
    """Lifecycle state of one dispatch batch in the global driver slot ledger.

    PENDING / IN_FLIGHT / CONFIRMED / PUBLISHED still hold their driver slots; FAILED and
    WITHDRAWN have released every slot they owned.

    ``IN_FLIGHT`` means "roster sent, ack still outstanding", so it is where the two-batch
    contention question is decided: a driver already on a sent roster stays with that batch
    and the new batch waits, rather than the same driver appearing under two batches.
    """

    PENDING = "PENDING"
    IN_FLIGHT = "IN_FLIGHT"
    CONFIRMED = "CONFIRMED"
    PUBLISHED = "PUBLISHED"
    FAILED = "FAILED"
    WITHDRAWN = "WITHDRAWN"

    @property
    def is_holding_slot(self) -> bool:
        """Whether a batch in this state may own a driver slot."""
        return self in _HOLDING_STATES

    @property
    def is_released(self) -> bool:
        """Whether a batch in this state has already returned all of its own slots."""
        return self in _RELEASED_STATES

    @property
    def is_committed(self) -> bool:
        """Whether a batch in this state has already dispatched or acked its roster.

        A committed owner can never be displaced, because a driver already present on a
        sent roster or covered by an ack would otherwise appear in two places.
        """
        return self in _COMMITTED_STATES

    @property
    def dispatch_rank(self) -> int:
        """Precedence rank used to arbitrate a contended driver.

        The rank captures how far a batch has progressed towards an actual dispatch:
        published > confirmed > in-flight > merely submitted.  Released states have no rank.
        """
        return _STATE_RANK.get(self, -1)


_HOLDING_STATES: frozenset[BatchState] = frozenset(
    {
        BatchState.PENDING,
        BatchState.IN_FLIGHT,
        BatchState.CONFIRMED,
        BatchState.PUBLISHED,
    }
)

_RELEASED_STATES: frozenset[BatchState] = frozenset(
    {
        BatchState.FAILED,
        BatchState.WITHDRAWN,
    }
)

_COMMITTED_STATES: frozenset[BatchState] = frozenset(
    {
        BatchState.IN_FLIGHT,
        BatchState.CONFIRMED,
        BatchState.PUBLISHED,
    }
)

_STATE_RANK: dict[BatchState, int] = {
    BatchState.PENDING: 0,
    BatchState.IN_FLIGHT: 1,
    BatchState.CONFIRMED: 2,
    BatchState.PUBLISHED: 3,
}


class ClaimOutcome(str, Enum):
    """Deterministic outcome of one batch's claim on one driver."""

    GRANTED = "GRANTED"
    PROMOTED_AFTER_OWNER_RELEASE = "PROMOTED_AFTER_OWNER_RELEASE"
    REASSIGNED_OVER_PENDING = "REASSIGNED_OVER_PENDING"
    PREEMPTED_BY_ACTIVE_PEER = "PREEMPTED_BY_ACTIVE_PEER"
    WAITING_FOR_PEER_ACK = "WAITING_FOR_PEER_ACK"
    WAITING_FOR_PEER_RELEASE = "WAITING_FOR_PEER_RELEASE"
    BLOCKED_BY_COMMITTED_OWNER = "BLOCKED_BY_COMMITTED_OWNER"
    BLOCKED_BY_PUBLISHED_ROSTER = "BLOCKED_BY_PUBLISHED_ROSTER"
    DUPLICATE_DRIVER_WITHIN_BATCH = "DUPLICATE_DRIVER_WITHIN_BATCH"
    RETRY_NEW_DRIVER_BLOCKED = "RETRY_NEW_DRIVER_BLOCKED"
    DRIVER_SET_FROZEN = "DRIVER_SET_FROZEN"


@dataclass(frozen=True)
class DriverClaim:
    """One candidate driver selected by a dispatch batch, derived from the existing packing entry."""

    driver_id: str
    request_id: str = ""
    dispatch_score: float = 0.0

    def __post_init__(self) -> None:
        if not str(self.driver_id).strip():
            raise ValueError("driver_id must be a non-empty string.")
        score = float(self.dispatch_score)
        if not math.isfinite(score):
            raise ValueError(f"dispatch_score for driver {self.driver_id!r} must be finite.")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DriverClaim":
        driver_id = raw.get("driver_id")
        if driver_id is None:
            raise ValueError("Driver claim is missing driver_id.")
        return cls(
            driver_id=str(driver_id),
            request_id=str(raw.get("request_id", "")),
            dispatch_score=float(raw.get("dispatch_score", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "driver_id": self.driver_id,
            "request_id": self.request_id,
            "dispatch_score": self.dispatch_score,
        }


@dataclass(frozen=True)
class ClaimDecision:
    """Auditable arbitration decision for one (batch, driver) claim."""

    batch_id: str
    driver_id: str
    request_id: str
    dispatch_score: float
    outcome: ClaimOutcome
    owner_batch_id: str | None = None
    blocking_batch_id: str | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "driver_id": self.driver_id,
            "request_id": self.request_id,
            "dispatch_score": self.dispatch_score,
            "outcome": self.outcome.value,
            "owner_batch_id": self.owner_batch_id,
            "blocking_batch_id": self.blocking_batch_id,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class BatchView:
    """Read-only snapshot of one dispatch batch's slot occupancy."""

    batch_id: str
    state: BatchState
    attempt: int
    submission_seq: int
    frozen_driver_ids: tuple[str, ...]
    active_driver_ids: tuple[str, ...]
    waiting_driver_ids: tuple[str, ...]
    published_roster_id: str | None = None
    last_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "state": self.state.value,
            "attempt": self.attempt,
            "submission_seq": self.submission_seq,
            "frozen_driver_ids": list(self.frozen_driver_ids),
            "active_driver_ids": list(self.active_driver_ids),
            "waiting_driver_ids": list(self.waiting_driver_ids),
            "published_roster_id": self.published_roster_id,
            "last_reason": self.last_reason,
        }


@dataclass(frozen=True)
class RosterEntry:
    """One publishable driver slot: exactly one driver, exactly one owning batch."""

    driver_id: str
    batch_id: str
    request_id: str
    dispatch_score: float
    owner_state: BatchState

    def to_dict(self) -> dict[str, Any]:
        return {
            "driver_id": self.driver_id,
            "batch_id": self.batch_id,
            "request_id": self.request_id,
            "dispatch_score": self.dispatch_score,
            "owner_state": self.owner_state.value,
        }


@dataclass(frozen=True)
class RosterPlan:
    """Current publishable driver roster plus every still-deferred contender."""

    plan_id: str
    checksum: str
    entries: tuple[RosterEntry, ...]
    deferred: tuple[ClaimDecision, ...]
    batches: tuple[BatchView, ...]
    publishable_driver_count: int
    contended_driver_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "checksum": self.checksum,
            "entries": [entry.to_dict() for entry in self.entries],
            "deferred": [decision.to_dict() for decision in self.deferred],
            "batches": [batch.to_dict() for batch in self.batches],
            "publishable_driver_count": self.publishable_driver_count,
            "contended_driver_count": self.contended_driver_count,
        }


@dataclass(frozen=True)
class BatchSubmissionResult:
    """Outcome of submitting or retrying one batch into the slot ledger."""

    accepted: bool
    batch: BatchView | None
    decisions: tuple[ClaimDecision, ...] = field(default_factory=tuple)
    error_code: str | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "batch": self.batch.to_dict() if self.batch is not None else None,
            "decisions": [decision.to_dict() for decision in self.decisions],
            "error_code": self.error_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class BatchTransitionResult:
    """Outcome of a batch lifecycle transition, including slots promoted after release."""

    accepted: bool
    batch: BatchView | None
    previous_state: BatchState | None = None
    promotions: tuple[ClaimDecision, ...] = field(default_factory=tuple)
    error_code: str | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "batch": self.batch.to_dict() if self.batch is not None else None,
            "previous_state": self.previous_state.value if self.previous_state is not None else None,
            "promotions": [decision.to_dict() for decision in self.promotions],
            "error_code": self.error_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class PublishedRoster:
    """Append-only, immutable snapshot of a driver roster that has already been dispatched."""

    roster_id: str
    version: int
    checksum: str
    entries: tuple[RosterEntry, ...]
    batch_ids: tuple[str, ...]
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "roster_id": self.roster_id,
            "version": self.version,
            "checksum": self.checksum,
            "entries": [entry.to_dict() for entry in self.entries],
            "batch_ids": list(self.batch_ids),
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class RosterPublishResult:
    """Outcome of publishing an immutable roster snapshot."""

    accepted: bool
    roster: PublishedRoster | None = None
    error_code: str | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "roster": self.roster.to_dict() if self.roster is not None else None,
            "error_code": self.error_code,
            "detail": self.detail,
        }
