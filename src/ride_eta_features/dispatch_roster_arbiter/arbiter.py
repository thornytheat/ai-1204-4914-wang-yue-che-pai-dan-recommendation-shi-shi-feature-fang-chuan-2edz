"""Deterministic driver-slot arbitration for two adjacent dispatch batches and immutable roster publication."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from ride_eta_features.core.watermark_wal_db import canonical_digest
from ride_eta_features.dispatch_roster_arbiter.contracts import (
    BatchState,
    BatchSubmissionResult,
    BatchTransitionResult,
    BatchView,
    ClaimDecision,
    ClaimOutcome,
    DriverClaim,
    PublishedRoster,
    RosterEntry,
    RosterPlan,
    RosterPublishResult,
)

# Error codes surfaced by the arbiter.  Plain strings so HTTP/CLI callers can forward them.
ERR_BATCH_ID_REQUIRED = "BATCH_ID_REQUIRED"
ERR_PUBLISHED_ROSTER_IMMUTABLE = "PUBLISHED_ROSTER_IMMUTABLE"
ERR_RETRY_NEW_DRIVER_BLOCKED = "RETRY_NEW_DRIVER_BLOCKED"
ERR_BATCH_RELEASED_RETRY_REQUIRED = "BATCH_RELEASED_RETRY_REQUIRED"
ERR_BATCH_ALREADY_CONFIRMED = "BATCH_ALREADY_CONFIRMED"
ERR_BATCH_NOT_DISPATCHING = "BATCH_NOT_DISPATCHING"
ERR_BATCH_NOT_FOUND = "BATCH_NOT_FOUND"
ERR_DRIVER_SET_FROZEN = "DRIVER_SET_FROZEN"
ERR_ROSTER_EMPTY = "ROSTER_EMPTY"

_GRANTING_OUTCOMES: frozenset[ClaimOutcome] = frozenset(
    {
        ClaimOutcome.GRANTED,
        ClaimOutcome.PROMOTED_AFTER_OWNER_RELEASE,
        ClaimOutcome.REASSIGNED_OVER_PENDING,
    }
)

# A roster may only be frozen once the batch has actually begun dispatching it.
_PUBLISHABLE_STATES: frozenset[BatchState] = frozenset(
    {BatchState.IN_FLIGHT, BatchState.CONFIRMED}
)

# A PENDING owner has sent nothing, so a batch already mid-dispatch may take the
# driver over.  A submitted-but-not-yet-dispatched batch is not "actively dispatching".
_ACTIVELY_DISPATCHING_STATES: frozenset[BatchState] = frozenset(
    {BatchState.IN_FLIGHT, BatchState.CONFIRMED}
)


@dataclass
class _BatchRecord:
    """Mutable internal bookkeeping for one batch (never exposed to callers)."""

    batch_id: str
    state: BatchState
    attempt: int
    submission_seq: int
    original_driver_ids: tuple[str, ...]
    claims: dict[str, DriverClaim]
    state_entered_seq: int = 0
    last_reason: str | None = None
    published_roster_id: str | None = None
    published_driver_ids: tuple[str, ...] | None = None


@dataclass
class _Candidate:
    """One holding batch's claim on one driver, carrying the arbitration key components."""

    batch_id: str
    claim: DriverClaim
    state: BatchState
    submission_seq: int
    state_entered_seq: int

    @property
    def key(self) -> tuple[int, int, int]:
        """Higher key wins: more advanced state, then earlier entry into that state, then earlier submission."""
        return (self.state.dispatch_rank, -self.state_entered_seq, -self.submission_seq)


class DispatchRosterArbiterEngine:
    """Arbitrates driver slots between simultaneously submitted adjacent dispatch batches.

    Invariants enforced by this engine:

    1. A driver is owned by at most one holding batch at any time, and only one
       ``RosterEntry`` can ever be emitted per driver.
    2. Releasing a batch (``FAILED`` / ``WITHDRAWN``) returns exactly the slots that
       batch currently owns; drivers held by any other batch are untouched.
    3. Retrying a released batch may only re-claim drivers from its original
       driver set; new drivers are refused as ``RETRY_NEW_DRIVER_BLOCKED`` and never
       consume a slot.
    4. Ownership is adjudicated on the actual states of the two batches, never on
       which batch happens to call first:

       * A ``PUBLISHED`` or ``CONFIRMED`` owner is committed and is never displaced.
       * An ``IN_FLIGHT`` owner has already dispatched (or is dispatching) its
         roster, so a merely ``PENDING`` challenger waits for that owner's ack or
         release instead of reassigning the driver and creating a second owner.
       * A ``PENDING`` owner that has not started dispatching *is* displaced by an
         ``IN_FLIGHT`` challenger, because nothing has been sent yet.  That is the
         one case where direct reassignment is safe.
       * Two simultaneously ``IN_FLIGHT`` batches never double-book: the batch that
         entered dispatch first keeps the driver and the later one retracts.
       * Two ``PENDING`` batches fall back to submission order.

       Ownership is sticky: once awarded, only a state change of the current owner
       (a release, a PENDING owner being displaced by a dispatching challenger, or
       that owner publishing a roster that does not contain the driver) can move a
       driver.  A losing batch advancing its own state can never win the driver back,
       so ownership cannot flip-flop or double-book.
    5. A published roster is append-only and immutable; later retries, failures,
       withdrawals, or repeated publishes of that batch are refused without
       touching the stored snapshot.  Publication also voids any claim the batch
       still held on a driver that did not make it into the frozen snapshot, so the
       peer batch can take that driver instead of it staying reserved forever.
    """

    def __init__(self, clock: Any | None = None) -> None:
        self._lock = threading.RLock()
        self._clock = clock or time.time
        self._records: dict[str, _BatchRecord] = {}
        self._owners: dict[str, str] = {}
        self._next_submission_seq = 1
        self._next_state_seq = 1
        self._published_rosters: list[PublishedRoster] = []
        self._published_driver_owner: dict[str, str] = {}

    # ------------------------------------------------------------------ inputs

    @staticmethod
    def normalize_claims(
        claims: Sequence[DriverClaim | Mapping[str, Any] | Any],
    ) -> tuple[list[DriverClaim], list[tuple[str, str]]]:
        """Normalize heterogeneous claim inputs, de-duplicating drivers within one batch.

        Returns ``(unique_claims_in_first_seen_order, duplicate_pairs)`` where the second
        element pairs each duplicate driver id with its request id.
        """
        unique: list[DriverClaim] = []
        seen: set[str] = set()
        duplicates: list[tuple[str, str]] = []
        for raw in claims:
            if isinstance(raw, DriverClaim):
                claim = raw
            elif isinstance(raw, Mapping):
                claim = DriverClaim.from_dict(dict(raw))
            else:
                driver_id = getattr(raw, "driver_id", None)
                if driver_id is None:
                    raise ValueError("Driver claim object must expose a driver_id attribute.")
                claim = DriverClaim(
                    driver_id=str(driver_id),
                    request_id=str(getattr(raw, "request_id", "")),
                    dispatch_score=float(getattr(raw, "dispatch_score", 0.0)),
                )
            if claim.driver_id in seen:
                duplicates.append((claim.driver_id, claim.request_id))
                continue
            seen.add(claim.driver_id)
            unique.append(claim)
        return unique, duplicates

    # --------------------------------------------------------------- public ops

    def submit_batch(
        self,
        batch_id: str,
        claims: Sequence[DriverClaim | Mapping[str, Any] | Any],
        submission_seq: int | None = None,
    ) -> BatchSubmissionResult:
        """Submit (or retry) a batch's candidate drivers into the global slot ledger."""
        with self._lock:
            batch_key = str(batch_id).strip()
            if not batch_key:
                return BatchSubmissionResult(
                    accepted=False,
                    batch=None,
                    error_code=ERR_BATCH_ID_REQUIRED,
                    detail="batch_id must be a non-empty string.",
                )

            unique_claims, duplicates = self.normalize_claims(claims)
            duplicate_decisions = tuple(
                ClaimDecision(
                    batch_id=batch_key,
                    driver_id=driver_id,
                    request_id=request_id,
                    dispatch_score=0.0,
                    outcome=ClaimOutcome.DUPLICATE_DRIVER_WITHIN_BATCH,
                    detail="Duplicate driver in the same submission; only the first claim is considered.",
                )
                for driver_id, request_id in duplicates
            )

            existing = self._records.get(batch_key)
            if existing is not None:
                return self._submit_existing(existing, unique_claims, duplicate_decisions)

            seq = self._resolve_submission_seq(submission_seq)
            record = _BatchRecord(
                batch_id=batch_key,
                state=BatchState.PENDING,
                attempt=1,
                submission_seq=seq,
                original_driver_ids=tuple(claim.driver_id for claim in unique_claims),
                claims={claim.driver_id: claim for claim in unique_claims},
                state_entered_seq=0,
            )
            self._records[batch_key] = record
            decisions = self._arbitrate_drivers(record.claims.keys())
            return BatchSubmissionResult(
                accepted=True,
                batch=self._view(record),
                decisions=tuple(decisions) + duplicate_decisions,
                detail="Batch admitted to the slot ledger.",
            )

    def mark_in_flight(self, batch_id: str) -> BatchTransitionResult:
        """Record that a batch has started dispatching its roster (PENDING -> IN_FLIGHT)."""
        return self._advance_state(
            batch_id,
            target=BatchState.IN_FLIGHT,
            allowed_from=frozenset({BatchState.PENDING}),
            idempotent_from=frozenset({BatchState.IN_FLIGHT}),
            reason="BATCH_DISPATCHING",
            detail="Batch is down-streaming its driver roster.",
        )

    def confirm_batch(self, batch_id: str) -> BatchTransitionResult:
        """Record a positive dispatch ack (PENDING/IN_FLIGHT -> CONFIRMED) and re-adjudicate."""
        return self._advance_state(
            batch_id,
            target=BatchState.CONFIRMED,
            allowed_from=frozenset({BatchState.PENDING, BatchState.IN_FLIGHT}),
            idempotent_from=frozenset({BatchState.CONFIRMED}),
            reason="BATCH_ACK_CONFIRMED",
            detail="Batch holds a committed ack; its slots can no longer be displaced.",
            allow_after_publish=True,
        )

    def fail_batch(self, batch_id: str, reason: str = "BATCH_FAILED") -> BatchTransitionResult:
        """Fail a batch and return exactly the slots it owns to the waiting queue."""
        return self._release(
            batch_id,
            target=BatchState.FAILED,
            reason=str(reason or "BATCH_FAILED"),
            detail="Batch failed; only its own slots were released.",
        )

    def withdraw_batch(self, batch_id: str, reason: str = "BATCH_WITHDRAWN") -> BatchTransitionResult:
        """Withdraw a batch and return exactly the slots it owns to the waiting queue."""
        return self._release(
            batch_id,
            target=BatchState.WITHDRAWN,
            reason=str(reason or "BATCH_WITHDRAWN"),
            detail="Batch withdrawn; only its own slots were released.",
        )

    def publish_roster(
        self,
        batch_id: str | None = None,
        roster_id: str | None = None,
    ) -> RosterPublishResult:
        """Freeze the currently dispatched driver slots into one immutable roster snapshot.

        With ``batch_id=None`` the whole dispatched part of the plan is frozen: every
        driver slot owned by a batch that has actually started dispatching, across both
        adjacent batches, appears exactly once.  Batches still ``PENDING`` are not frozen
        and keep competing for the drivers that were not dispatched yet.  Passing a
        ``batch_id`` freezes only that batch's owned slots.  Every contributing batch is
        moved to ``PUBLISHED`` and its snapshot becomes immutable.
        """
        with self._lock:
            target_records: list[_BatchRecord] = []
            if batch_id is not None:
                record = self._records.get(str(batch_id))
                if record is None:
                    return RosterPublishResult(
                        accepted=False,
                        error_code=ERR_BATCH_NOT_FOUND,
                        detail=f"Unknown batch: {batch_id}",
                    )
                if record.state is BatchState.PUBLISHED:
                    existing = self._find_roster(record.published_roster_id)
                    return RosterPublishResult(
                        accepted=True,
                        roster=existing,
                        detail="Batch roster already published; snapshot returned unchanged.",
                    )
                if record.state.is_released:
                    return RosterPublishResult(
                        accepted=False,
                        error_code=ERR_BATCH_RELEASED_RETRY_REQUIRED,
                        detail="A failed or withdrawn batch must be retried before it can publish.",
                    )
                if record.state not in _PUBLISHABLE_STATES:
                    return RosterPublishResult(
                        accepted=False,
                        error_code=ERR_BATCH_NOT_DISPATCHING,
                        detail="Only a batch already dispatching (in-flight or confirmed) may publish a roster.",
                    )
                target_records = [record]
            else:
                target_records = [
                    record
                    for record in self._records.values()
                    if record.state in _PUBLISHABLE_STATES
                ]

            owned_by_record = {
                record.batch_id: sorted(
                    driver_id
                    for driver_id, owner_batch in self._owners.items()
                    if owner_batch == record.batch_id
                )
                for record in target_records
            }
            contributing = [
                record for record in target_records if owned_by_record[record.batch_id]
            ]
            if not contributing:
                return RosterPublishResult(
                    accepted=False,
                    error_code=ERR_ROSTER_EMPTY,
                    detail="No driver slot is owned by a publishable batch; nothing to publish.",
                )

            entries = tuple(
                RosterEntry(
                    driver_id=driver_id,
                    batch_id=record.batch_id,
                    request_id=record.claims[driver_id].request_id,
                    dispatch_score=record.claims[driver_id].dispatch_score,
                    owner_state=BatchState.PUBLISHED,
                )
                for record in contributing
                for driver_id in owned_by_record[record.batch_id]
            )
            batch_ids = tuple(record.batch_id for record in contributing)
            payload = {
                "entries": [entry.to_dict() for entry in entries],
                "batch_ids": list(batch_ids),
            }
            checksum = canonical_digest(payload)
            version = len(self._published_rosters) + 1
            digest_roster_id = roster_id or f"roster_v{version}_{checksum[:12]}"
            roster = PublishedRoster(
                roster_id=digest_roster_id,
                version=version,
                checksum=checksum,
                entries=entries,
                batch_ids=batch_ids,
                created_at=round(float(self._clock()), 6),
            )
            self._published_rosters.append(roster)
            for entry in entries:
                self._published_driver_owner[entry.driver_id] = entry.batch_id
            for record in contributing:
                record.state = BatchState.PUBLISHED
                record.state_entered_seq = self._next_state_seq
                self._next_state_seq += 1
                record.published_roster_id = digest_roster_id
                record.published_driver_ids = tuple(owned_by_record[record.batch_id])
                record.last_reason = "ROSTER_PUBLISHED"

            # Claims that did not make it into the frozen snapshot are now void.  Re-run
            # arbitration over them so no stale ownership survives publication and any
            # peer batch still competing for those drivers is resolved consistently.
            voided: list[str] = []
            for record in contributing:
                frozen = set(record.published_driver_ids or ())
                voided.extend(
                    driver_id for driver_id in record.claims if driver_id not in frozen
                )
            if voided:
                self._arbitrate_drivers(voided)

            return RosterPublishResult(
                accepted=True,
                roster=roster,
                detail="Roster snapshot published; it is now immutable.",
            )

    def roster_plan(self) -> RosterPlan:
        """Compute the currently publishable (not yet dispatched) driver roster."""
        with self._lock:
            entries: list[RosterEntry] = []
            for driver_id, owner_batch in self._owners.items():
                record = self._records.get(owner_batch)
                if record is None or not record.state.is_holding_slot:
                    continue
                if record.state is BatchState.PUBLISHED:
                    # Already dispatched; its immutable snapshot is exposed via list_published_rosters().
                    continue
                claim = record.claims.get(driver_id)
                if claim is None:
                    continue
                entries.append(
                    RosterEntry(
                        driver_id=driver_id,
                        batch_id=record.batch_id,
                        request_id=claim.request_id,
                        dispatch_score=claim.dispatch_score,
                        owner_state=record.state,
                    )
                )
            entries.sort(key=lambda entry: entry.driver_id)

            deferred: list[ClaimDecision] = []
            contended = 0
            for driver_id in sorted(self._driver_ids()):
                decisions = self._driver_decisions(driver_id)
                if len(decisions) > 1:
                    contended += 1
                for decision in decisions:
                    if decision.outcome in _GRANTING_OUTCOMES:
                        continue
                    batch = self._records.get(decision.batch_id)
                    if (
                        batch is None
                        or not batch.state.is_holding_slot
                        or batch.state is BatchState.PUBLISHED
                    ):
                        continue
                    deferred.append(decision)
            deferred.sort(key=lambda item: (item.driver_id, -self._records[item.batch_id].submission_seq))

            checksum = canonical_digest(
                {
                    "entries": [
                        {
                            "driver_id": entry.driver_id,
                            "batch_id": entry.batch_id,
                            "request_id": entry.request_id,
                            "dispatch_score": entry.dispatch_score,
                            "owner_state": entry.owner_state.value,
                        }
                        for entry in entries
                    ],
                    "batch_states": {
                        batch_id: record.state.value
                        for batch_id, record in sorted(self._records.items())
                        if record.state.is_holding_slot and record.state is not BatchState.PUBLISHED
                    },
                }
            )
            return RosterPlan(
                plan_id=f"plan_{checksum[:16]}",
                checksum=checksum,
                entries=tuple(entries),
                deferred=tuple(deferred),
                batches=tuple(self._view(record) for _, record in sorted(self._records.items())),
                publishable_driver_count=len(entries),
                contended_driver_count=contended,
            )

    def get_batch(self, batch_id: str) -> BatchView | None:
        with self._lock:
            record = self._records.get(str(batch_id))
            return self._view(record) if record is not None else None

    def list_batches(self) -> list[BatchView]:
        with self._lock:
            return [
                self._view(record)
                for _, record in sorted(self._records.items(), key=lambda item: item[1].submission_seq)
            ]

    def list_published_rosters(self) -> list[PublishedRoster]:
        with self._lock:
            return list(self._published_rosters)

    def snapshot(self) -> dict[str, Any]:
        """Return a deep, JSON-serializable copy of the entire ledger state.

        This is the durability boundary for the in-memory arbiter: callers persist the
        snapshot and later feed it back through ``restore`` so a restarted process never
        re-allocates a driver slot that was already claimed or published.
        """
        with self._lock:
            return json.loads(
                json.dumps(
                    {
                        "next_submission_seq": self._next_submission_seq,
                        "next_state_seq": self._next_state_seq,
                        "owners": dict(self._owners),
                        "published_driver_owner": dict(self._published_driver_owner),
                        "published_rosters": [roster.to_dict() for roster in self._published_rosters],
                        "records": [
                            {
                                "batch_id": record.batch_id,
                                "state": record.state.value,
                                "attempt": record.attempt,
                                "submission_seq": record.submission_seq,
                                "state_entered_seq": record.state_entered_seq,
                                "original_driver_ids": list(record.original_driver_ids),
                                "claims": [claim.to_dict() for claim in record.claims.values()],
                                "last_reason": record.last_reason,
                                "published_roster_id": record.published_roster_id,
                                "published_driver_ids": (
                                    list(record.published_driver_ids)
                                    if record.published_driver_ids is not None
                                    else None
                                ),
                            }
                            for record in sorted(
                                self._records.values(), key=lambda r: r.submission_seq
                            )
                        ],
                    },
                    sort_keys=True,
                )
            )

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        """Restore ledger state previously produced by ``snapshot``."""
        with self._lock:
            records: dict[str, _BatchRecord] = {}
            for raw in snapshot.get("records", []):
                claims = {
                    claim["driver_id"]: DriverClaim.from_dict(claim)
                    for claim in raw.get("claims", [])
                }
                published_driver_ids = raw.get("published_driver_ids")
                records[str(raw["batch_id"])] = _BatchRecord(
                    batch_id=str(raw["batch_id"]),
                    state=BatchState(raw["state"]),
                    attempt=int(raw["attempt"]),
                    submission_seq=int(raw["submission_seq"]),
                    original_driver_ids=tuple(str(d) for d in raw.get("original_driver_ids", [])),
                    claims=claims,
                    state_entered_seq=int(raw.get("state_entered_seq", 0)),
                    last_reason=raw.get("last_reason"),
                    published_roster_id=raw.get("published_roster_id"),
                    published_driver_ids=(
                        tuple(str(d) for d in published_driver_ids)
                        if published_driver_ids is not None
                        else None
                    ),
                )
            rosters = [
                PublishedRoster(
                    roster_id=str(raw["roster_id"]),
                    version=int(raw["version"]),
                    checksum=str(raw["checksum"]),
                    entries=tuple(
                        RosterEntry(
                            driver_id=str(entry["driver_id"]),
                            batch_id=str(entry["batch_id"]),
                            request_id=str(entry["request_id"]),
                            dispatch_score=float(entry["dispatch_score"]),
                            owner_state=BatchState(entry["owner_state"]),
                        )
                        for entry in raw.get("entries", [])
                    ),
                    batch_ids=tuple(str(b) for b in raw.get("batch_ids", [])),
                    created_at=float(raw["created_at"]),
                )
                for raw in snapshot.get("published_rosters", [])
            ]
            self._records = records
            self._owners = {str(k): str(v) for k, v in snapshot.get("owners", {}).items()}
            self._published_driver_owner = {
                str(k): str(v) for k, v in snapshot.get("published_driver_owner", {}).items()
            }
            self._published_rosters = rosters
            self._next_submission_seq = int(snapshot.get("next_submission_seq", 1))
            self._next_state_seq = int(snapshot.get("next_state_seq", 1))

    def owner_of(self, driver_id: str) -> str | None:
        with self._lock:
            return self._owners.get(str(driver_id))

    def published_owner_of(self, driver_id: str) -> str | None:
        with self._lock:
            return self._published_driver_owner.get(str(driver_id))

    # -------------------------------------------------------------- submissions

    def _submit_existing(
        self,
        record: _BatchRecord,
        claims: list[DriverClaim],
        duplicate_decisions: tuple[ClaimDecision, ...],
    ) -> BatchSubmissionResult:
        if record.state is BatchState.PUBLISHED:
            return BatchSubmissionResult(
                accepted=False,
                batch=self._view(record),
                decisions=duplicate_decisions,
                error_code=ERR_PUBLISHED_ROSTER_IMMUTABLE,
                detail="A published roster can never be changed by a later retry.",
            )
        if record.state.is_holding_slot:
            new_drivers = sorted(
                claim.driver_id
                for claim in claims
                if claim.driver_id not in record.claims
            )
            if new_drivers:
                return BatchSubmissionResult(
                    accepted=False,
                    batch=self._view(record),
                    decisions=tuple(
                        ClaimDecision(
                            batch_id=record.batch_id,
                            driver_id=driver_id,
                            request_id="",
                            dispatch_score=0.0,
                            outcome=ClaimOutcome.DRIVER_SET_FROZEN,
                            detail="A holding batch's driver set is frozen; no new slot was allocated.",
                        )
                        for driver_id in new_drivers
                    )
                    + duplicate_decisions,
                    error_code=ERR_DRIVER_SET_FROZEN,
                    detail=f"Resubmission introduced unfrozen drivers: {', '.join(new_drivers)}",
                )
            return BatchSubmissionResult(
                accepted=True,
                batch=self._view(record),
                decisions=duplicate_decisions,
                detail="Idempotent resubmission of an already holding batch.",
            )

        # Retry of a failed or withdrawn batch: the driver set may shrink but must never grow.
        # Refuse the whole retry up front so no partial re-claim can allocate a new slot.
        original = set(record.original_driver_ids)
        new_drivers = sorted(claim.driver_id for claim in claims if claim.driver_id not in original)
        if new_drivers:
            refused = tuple(
                ClaimDecision(
                    batch_id=record.batch_id,
                    driver_id=driver_id,
                    request_id="",
                    dispatch_score=0.0,
                    outcome=ClaimOutcome.RETRY_NEW_DRIVER_BLOCKED,
                    detail="A retry may only reclaim its original drivers; no new slot is allocated.",
                )
                for driver_id in new_drivers
            )
            return BatchSubmissionResult(
                accepted=False,
                batch=self._view(record),
                decisions=refused + duplicate_decisions,
                error_code=ERR_RETRY_NEW_DRIVER_BLOCKED,
                detail=(
                    "Retry refused wholesale: it introduced drivers outside the original quota "
                    f"({', '.join(new_drivers)})."
                ),
            )

        record.state = BatchState.PENDING
        record.state_entered_seq = 0
        record.attempt += 1
        record.claims = {claim.driver_id: claim for claim in claims}
        record.last_reason = None
        decisions = self._arbitrate_drivers(record.claims.keys())
        return BatchSubmissionResult(
            accepted=True,
            batch=self._view(record),
            decisions=tuple(decisions) + duplicate_decisions,
            detail=(
                f"Batch retry attempt {record.attempt} admitted with its original driver quota; "
                "no new slot was allocated."
            ),
        )

    def _resolve_submission_seq(self, submission_seq: int | None) -> int:
        if submission_seq is None:
            seq = self._next_submission_seq
            self._next_submission_seq += 1
            return seq
        seq = int(submission_seq)
        self._next_submission_seq = max(self._next_submission_seq, seq + 1)
        return seq

    # ----------------------------------------------------------------- states

    def _advance_state(
        self,
        batch_id: str,
        target: BatchState,
        allowed_from: frozenset[BatchState],
        idempotent_from: frozenset[BatchState],
        reason: str,
        detail: str,
        allow_after_publish: bool = False,
    ) -> BatchTransitionResult:
        with self._lock:
            record = self._records.get(str(batch_id))
            if record is None:
                return BatchTransitionResult(
                    accepted=False,
                    batch=None,
                    error_code=ERR_BATCH_NOT_FOUND,
                    detail=f"Unknown batch: {batch_id}",
                )
            if record.state is BatchState.PUBLISHED:
                if allow_after_publish:
                    return BatchTransitionResult(
                        accepted=True,
                        batch=self._view(record),
                        previous_state=record.state,
                        detail="Ack recorded; the published roster stays byte-for-byte unchanged.",
                    )
                return BatchTransitionResult(
                    accepted=False,
                    batch=self._view(record),
                    previous_state=record.state,
                    error_code=ERR_PUBLISHED_ROSTER_IMMUTABLE,
                    detail="A published roster can never be changed by a later state transition.",
                )
            if record.state in idempotent_from:
                return BatchTransitionResult(
                    accepted=True,
                    batch=self._view(record),
                    previous_state=record.state,
                    detail="State already recorded; no slot changes.",
                )
            if record.state.is_released:
                return BatchTransitionResult(
                    accepted=False,
                    batch=self._view(record),
                    previous_state=record.state,
                    error_code=ERR_BATCH_RELEASED_RETRY_REQUIRED,
                    detail="Released batches must be retried before advancing.",
                )
            if record.state not in allowed_from:
                return BatchTransitionResult(
                    accepted=False,
                    batch=self._view(record),
                    previous_state=record.state,
                    error_code=ERR_BATCH_ALREADY_CONFIRMED,
                    detail=f"Cannot move batch from {record.state.value} to {target.value}.",
                )

            previous = record.state
            record.state = target
            record.state_entered_seq = self._next_state_seq
            self._next_state_seq += 1
            record.last_reason = reason
            decisions = self._arbitrate_drivers(self._competing_drivers(record))
            promotions = tuple(
                decision
                for decision in decisions
                if decision.batch_id == record.batch_id
                and decision.outcome in _GRANTING_OUTCOMES
            )
            return BatchTransitionResult(
                accepted=True,
                batch=self._view(record),
                previous_state=previous,
                promotions=promotions,
                detail=detail,
            )

    def _release(
        self,
        batch_id: str,
        target: BatchState,
        reason: str,
        detail: str,
    ) -> BatchTransitionResult:
        with self._lock:
            record = self._records.get(str(batch_id))
            if record is None:
                return BatchTransitionResult(
                    accepted=False,
                    batch=None,
                    error_code=ERR_BATCH_NOT_FOUND,
                    detail=f"Unknown batch: {batch_id}",
                )
            if record.state is BatchState.PUBLISHED:
                return BatchTransitionResult(
                    accepted=False,
                    batch=self._view(record),
                    previous_state=record.state,
                    error_code=ERR_PUBLISHED_ROSTER_IMMUTABLE,
                    detail="A published roster can never be changed by a later failure or withdrawal.",
                )
            if record.state is target:
                return BatchTransitionResult(
                    accepted=True,
                    batch=self._view(record),
                    previous_state=record.state,
                    detail="Batch already released; idempotent no-op.",
                )
            if record.state.is_released:
                return BatchTransitionResult(
                    accepted=False,
                    batch=self._view(record),
                    previous_state=record.state,
                    error_code=ERR_BATCH_RELEASED_RETRY_REQUIRED,
                    detail=f"Batch is already released as {record.state.value}.",
                )

            # Only slots currently owned by this batch are released.
            previous = record.state
            released_drivers = [
                driver_id for driver_id, owner in self._owners.items() if owner == record.batch_id
            ]
            for driver_id in released_drivers:
                del self._owners[driver_id]

            record.state = target
            record.state_entered_seq = self._next_state_seq
            self._next_state_seq += 1
            record.last_reason = reason

            decisions = self._arbitrate_drivers(
                record.claims.keys(),
                released_drivers=set(released_drivers),
            )
            promotions = tuple(
                decision
                for decision in decisions
                if decision.batch_id != record.batch_id
                and decision.outcome in _GRANTING_OUTCOMES
            )
            return BatchTransitionResult(
                accepted=True,
                batch=self._view(record),
                previous_state=previous,
                promotions=promotions,
                detail=detail,
            )

    # ------------------------------------------------------------- arbitration

    def _competing_drivers(self, record: _BatchRecord) -> Iterable[str]:
        """Drivers a batch should re-adjudicate after changing state.

        A published batch only competes for the drivers frozen into its snapshot; its
        other claims can no longer take a slot.  Every other holding batch re-adjudicates
        all of its claims, so a PENDING owner can be displaced by a dispatch start.
        """
        if record.state is BatchState.PUBLISHED:
            return tuple(record.published_driver_ids or ())
        return tuple(record.claims.keys())

    def _candidates_for(self, driver_id: str) -> list[_Candidate]:
        candidates: list[_Candidate] = []
        for record in self._records.values():
            if not record.state.is_holding_slot:
                continue
            if record.state is BatchState.PUBLISHED:
                if not record.published_driver_ids or driver_id not in record.published_driver_ids:
                    continue
            claim = record.claims.get(driver_id)
            if claim is None:
                continue
            candidates.append(
                _Candidate(
                    batch_id=record.batch_id,
                    claim=claim,
                    state=record.state,
                    submission_seq=record.submission_seq,
                    state_entered_seq=record.state_entered_seq,
                )
            )
        return candidates

    def _arbitrate_drivers(
        self,
        driver_ids: Iterable[str],
        released_drivers: set[str] | None = None,
    ) -> list[ClaimDecision]:
        released = released_drivers or set()
        decisions: list[ClaimDecision] = []
        for driver_id in dict.fromkeys(str(d) for d in driver_ids):
            decisions.extend(
                self._arbitrate_driver(driver_id, released=driver_id in released)
            )
        decisions.sort(key=lambda item: (item.driver_id, -self._rank_of(item.outcome)))
        return decisions

    def _arbitrate_driver(self, driver_id: str, released: bool = False) -> list[ClaimDecision]:
        candidates = self._candidates_for(driver_id)
        if not candidates:
            self._owners.pop(driver_id, None)
            return []

        previous_owner = self._owners.get(driver_id)
        previous_record = self._records.get(previous_owner) if previous_owner else None

        if previous_owner is None or previous_record is None or previous_record.state.is_released:
            # Free slot: the most advanced waiting claim takes it.
            winner = max(candidates, key=lambda c: c.key)
            winner_outcome = (
                ClaimOutcome.PROMOTED_AFTER_OWNER_RELEASE if released else ClaimOutcome.GRANTED
            )
            winner_detail = (
                "Previous owner released this slot; the contention queue promoted this batch."
                if released
                else "Batch owns the driver slot."
            )
        else:
            owner_candidate = next(
                (c for c in candidates if c.batch_id == previous_owner), None
            )
            if owner_candidate is None:
                winner = max(candidates, key=lambda c: c.key)
                winner_outcome = ClaimOutcome.GRANTED
                winner_detail = "Uncontested claim awarded the driver slot."
            elif not previous_record.state.is_committed:
                # A PENDING owner has not sent anything, so direct reassignment is safe.
                # Challenge only with batches that are actually mid-dispatch (IN_FLIGHT /
                # CONFIRMED); a published batch's frozen slots were already settled.
                active = [
                    c for c in candidates if c.state in _ACTIVELY_DISPATCHING_STATES
                ]
                if active:
                    winner = max(active, key=lambda c: c.key)
                    winner_outcome = ClaimOutcome.REASSIGNED_OVER_PENDING
                    winner_detail = (
                        f"Previous owner {previous_owner} had not started dispatching; "
                        "the actively dispatching batch takes the driver."
                    )
                else:
                    winner = owner_candidate
                    winner_outcome = ClaimOutcome.GRANTED
                    winner_detail = "Batch owns the driver slot."
            else:
                # A committed owner (in flight, confirmed, or published) is never displaced.
                winner = owner_candidate
                winner_outcome = ClaimOutcome.GRANTED
                winner_detail = "Batch owns the driver slot."

        self._owners[driver_id] = winner.batch_id

        decisions: list[ClaimDecision] = []
        for candidate in sorted(candidates, key=lambda c: c.key, reverse=True):
            is_winner = candidate.batch_id == winner.batch_id
            if is_winner:
                outcome = winner_outcome
                detail = winner_detail
                owner_batch_id = None
                blocking_batch_id = None
            else:
                outcome, detail = self._loser_outcome(candidate, winner)
                owner_batch_id = winner.batch_id
                blocking_batch_id = winner.batch_id
            decisions.append(
                ClaimDecision(
                    batch_id=candidate.batch_id,
                    driver_id=driver_id,
                    request_id=candidate.claim.request_id,
                    dispatch_score=candidate.claim.dispatch_score,
                    outcome=outcome,
                    owner_batch_id=owner_batch_id,
                    blocking_batch_id=blocking_batch_id,
                    detail=detail,
                )
            )
        return decisions

    def _loser_outcome(
        self,
        candidate: _Candidate,
        winner: _Candidate,
    ) -> tuple[ClaimOutcome, str]:
        if winner.state is BatchState.PUBLISHED:
            return (
                ClaimOutcome.BLOCKED_BY_PUBLISHED_ROSTER,
                "Driver is already frozen in a published roster.",
            )
        if winner.state is BatchState.CONFIRMED:
            return (
                ClaimOutcome.BLOCKED_BY_COMMITTED_OWNER,
                "Driver is owned by a confirmed batch; waiting for an explicit release.",
            )
        if winner.state is BatchState.IN_FLIGHT:
            if candidate.state is BatchState.IN_FLIGHT:
                return (
                    ClaimOutcome.PREEMPTED_BY_ACTIVE_PEER,
                    "Both batches are dispatching; the batch that started first keeps the driver "
                    "and the later one must retract to avoid a double booking.",
                )
            return (
                ClaimOutcome.WAITING_FOR_PEER_ACK,
                "Owner is still dispatching; this batch waits for the owner's ack or release.",
            )
        return (
            ClaimOutcome.WAITING_FOR_PEER_RELEASE,
            "Owner has not started dispatching; this batch waits behind the earlier submission.",
        )

    def _driver_decisions(self, driver_id: str) -> list[ClaimDecision]:
        candidates = self._candidates_for(driver_id)
        if not candidates:
            return []
        owner_batch = self._owners.get(driver_id)
        winner = (
            next((c for c in candidates if c.batch_id == owner_batch), None)
            if owner_batch is not None
            else None
        )
        if winner is None:
            winner = max(candidates, key=lambda c: c.key)
        decisions: list[ClaimDecision] = []
        for candidate in sorted(candidates, key=lambda c: c.key, reverse=True):
            is_winner = candidate.batch_id == winner.batch_id
            if is_winner:
                outcome = ClaimOutcome.GRANTED
                detail = "Batch owns the driver slot."
                owner_batch_id = None
                blocking_batch_id = None
            else:
                outcome, detail = self._loser_outcome(candidate, winner)
                owner_batch_id = winner.batch_id
                blocking_batch_id = winner.batch_id
            decisions.append(
                ClaimDecision(
                    batch_id=candidate.batch_id,
                    driver_id=driver_id,
                    request_id=candidate.claim.request_id,
                    dispatch_score=candidate.claim.dispatch_score,
                    outcome=outcome,
                    owner_batch_id=owner_batch_id,
                    blocking_batch_id=blocking_batch_id,
                    detail=detail,
                )
            )
        return decisions

    @staticmethod
    def _rank_of(outcome: ClaimOutcome) -> int:
        if outcome in _GRANTING_OUTCOMES:
            return 10
        if outcome in (ClaimOutcome.WAITING_FOR_PEER_ACK, ClaimOutcome.WAITING_FOR_PEER_RELEASE):
            return 5
        if outcome is ClaimOutcome.PREEMPTED_BY_ACTIVE_PEER:
            return 1
        return 0

    # ----------------------------------------------------------------- views

    def _view(self, record: _BatchRecord) -> BatchView:
        active = tuple(
            sorted(driver_id for driver_id, owner in self._owners.items() if owner == record.batch_id)
        )
        waiting = tuple(
            sorted(
                driver_id
                for driver_id in record.claims
                if self._owners.get(driver_id) != record.batch_id
            )
        )
        return BatchView(
            batch_id=record.batch_id,
            state=record.state,
            attempt=record.attempt,
            submission_seq=record.submission_seq,
            frozen_driver_ids=tuple(record.claims.keys()),
            active_driver_ids=active,
            waiting_driver_ids=waiting,
            published_roster_id=record.published_roster_id,
            last_reason=record.last_reason,
        )

    def _driver_ids(self) -> set[str]:
        ids: set[str] = set(self._owners.keys())
        for record in self._records.values():
            if record.state.is_holding_slot:
                ids.update(record.claims.keys())
        return ids

    def _find_roster(self, roster_id: str | None) -> PublishedRoster | None:
        if roster_id is None:
            return None
        for roster in self._published_rosters:
            if roster.roster_id == roster_id:
                return roster
        return None
