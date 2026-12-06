"""Unit tests for two-adjacent-batch dispatch slot arbitration and immutable roster publication."""

from __future__ import annotations

import unittest

from ride_eta_features.dispatch_batch_packer.contracts import (
    DispatchFeatureBatch,
    DispatchFeatureRequest,
)
from ride_eta_features.dispatch_batch_packer.service import DispatchBatchPackerService
from ride_eta_features.dispatch_roster_arbiter.contracts import (
    BatchState,
    ClaimOutcome,
    DriverClaim,
)
from ride_eta_features.dispatch_roster_arbiter.service import DispatchRosterArbiterService
from ride_eta_features.zone_prior_backfill.contracts import BackfillTier, ResolvedZoneFeature


def _zones() -> dict[str, ResolvedZoneFeature]:
    return {
        zone_id: ResolvedZoneFeature(
            zone_id=zone_id,
            district_id="dist_test",
            version_id="v2.0-welford-eta",
            config_fingerprint="fp_test_v2",
            tier=BackfillTier.LIVE_FRESH,
            prior_source_key="test",
            feature_vector=(1.4, 50.0, 210.0, -0.2, 24.0),
            reference_means=(1.4, 50.0, 215.0, -0.25, 22.0),
            reference_stds=(0.18, 12.0, 38.0, 0.14, 4.5),
            raw_confidence=0.85,
            calibrated_confidence=0.78,
            ood_distance=0.4,
            ood_rejected=False,
            ood_reason="IN_DISTRIBUTION",
            valid_event_count=3,
        )
        for zone_id in ("zone_cbd_01", "zone_techpark_n3", "zone_airport_t2")
    }


def _packed_batch(batch_id: str, drivers: list[tuple[str, str]], zones) -> DispatchFeatureBatch:
    requests = [
        DispatchFeatureRequest(
            request_id=request_id,
            driver_id=driver_id,
            zone_id="zone_cbd_01",
            target_zone_id="zone_techpark_n3",
            route_detour_km=1.0 + idx * 0.1,
            trajectory_steps=(
                (1.35, 42.0, 195.0, -0.22, 24.5),
                (1.42, 48.0, 210.0, -0.28, 22.1),
            ),
        )
        for idx, (driver_id, request_id) in enumerate(drivers)
    ]
    return DispatchBatchPackerService().pack_requests(batch_id, requests, zones)


def _outcomes(result) -> dict[str, ClaimOutcome]:
    return {decision.driver_id: decision.outcome for decision in result.decisions}


class TestDispatchRosterArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self.arbiter = DispatchRosterArbiterService()

    def _granted_drivers(self, batch_id: str) -> list[str]:
        view = self.arbiter.batch(batch_id)
        assert view is not None
        return list(view.active_driver_ids)

    def _assert_single_owner_per_driver(self) -> None:
        """Every driver appears at most once across the whole publishable plan."""
        plan = self.arbiter.plan()
        drivers = [entry.driver_id for entry in plan.entries]
        self.assertEqual(len(drivers), len(set(drivers)))
        counts = {driver: 0 for driver in drivers}
        for entry in plan.entries:
            counts[entry.driver_id] += 1
        self.assertTrue(all(count == 1 for count in counts.values()))

    # ------------------------------------------------------- one slot per driver

    def test_same_driver_in_two_batches_yields_one_publishable_slot(self) -> None:
        """Two batches both select drv_1001; the publishable roster lists that driver once."""
        first = self.arbiter.submit(
            "batch_pm_01",
            [DriverClaim("drv_1001", "req_a"), DriverClaim("drv_2001", "req_b")],
        )
        second = self.arbiter.submit(
            "batch_pm_02",
            [DriverClaim("drv_1001", "req_c"), DriverClaim("drv_3001", "req_d")],
        )
        self.assertTrue(first.accepted)
        self.assertTrue(second.accepted)

        plan = self.arbiter.plan()
        self.assertEqual(plan.publishable_driver_count, 3)
        self._assert_single_owner_per_driver()
        self.assertEqual(plan.contended_driver_count, 1)

        entries = {entry.driver_id: entry for entry in plan.entries}
        self.assertEqual(len(entries), 3)
        self.assertEqual(entries["drv_1001"].batch_id, "batch_pm_01")
        self.assertEqual(entries["drv_3001"].batch_id, "batch_pm_02")

    def test_batch_internal_duplicate_driver_is_collapsed(self) -> None:
        """A batch that claims the same driver twice cannot take two slots."""
        result = self.arbiter.submit(
            "batch_dup",
            [DriverClaim("drv_9", "req_1"), DriverClaim("drv_9", "req_2")],
        )
        self.assertTrue(result.accepted)
        dup = [d for d in result.decisions if d.outcome is ClaimOutcome.DUPLICATE_DRIVER_WITHIN_BATCH]
        self.assertEqual(len(dup), 1)
        plan = self.arbiter.plan()
        self.assertEqual([entry.driver_id for entry in plan.entries], ["drv_9"])

    # -------------------------------------- pending owner vs dispatching challenger

    def test_new_batch_wins_driver_only_when_old_batch_not_yet_dispatching(self) -> None:
        """Old batch still PENDING: the new batch may safely reassign the driver directly."""
        self.arbiter.submit("batch_old", [DriverClaim("drv_77", "old_req")])
        self.arbiter.submit("batch_new", [DriverClaim("drv_77", "new_req")])
        # The new batch actually starts dispatching while the old one has not.
        self.arbiter.mark_in_flight("batch_new")

        view_old = self.arbiter.batch("batch_old")
        view_new = self.arbiter.batch("batch_new")
        assert view_old is not None and view_new is not None
        self.assertEqual(view_old.state, BatchState.PENDING)
        self.assertEqual(view_new.state, BatchState.IN_FLIGHT)
        # Nothing was sent by the old batch, so the dispatching batch owns drv_77 outright.
        self.assertEqual(self.arbiter.owner_of("drv_77"), "batch_new")
        self.assertEqual(list(view_new.active_driver_ids), ["drv_77"])
        self.assertEqual(list(view_old.active_driver_ids), [])
        self.assertEqual(list(view_old.waiting_driver_ids), ["drv_77"])
        self._assert_single_owner_per_driver()

    def test_new_batch_waits_when_old_batch_already_dispatching(self) -> None:
        """Old batch IN_FLIGHT: the new batch must wait for the ack instead of double-booking."""
        self.arbiter.submit("batch_old", [DriverClaim("drv_88", "old_req")])
        self.arbiter.mark_in_flight("batch_old")
        self.arbiter.mark_in_flight("batch_new")
        result = self.arbiter.submit("batch_new", [DriverClaim("drv_88", "new_req")])

        self.assertIn(ClaimOutcome.WAITING_FOR_PEER_ACK, _outcomes(result).values())
        self.assertEqual(self.arbiter.owner_of("drv_88"), "batch_old")
        plan = self.arbiter.plan()
        deferred = [d for d in plan.deferred if d.driver_id == "drv_88"]
        self.assertEqual(len(deferred), 1)
        self.assertEqual(deferred[0].batch_id, "batch_new")
        self._assert_single_owner_per_driver()

    def test_two_batches_both_in_flight_do_not_double_book(self) -> None:
        """Both batches are dispatching: the earlier one keeps the driver, the later retracts."""
        self.arbiter.submit("batch_a", [DriverClaim("drv_55", "a")])
        self.arbiter.mark_in_flight("batch_a")
        self.arbiter.submit("batch_b", [DriverClaim("drv_55", "b")])
        self.arbiter.mark_in_flight("batch_b")

        self.assertEqual(self.arbiter.owner_of("drv_55"), "batch_a")
        plan = self.arbiter.plan()
        deferrals = [d for d in plan.deferred if d.driver_id == "drv_55"]
        self.assertEqual(deferrals[0].outcome, ClaimOutcome.PREEMPTED_BY_ACTIVE_PEER)
        self.assertEqual(deferrals[0].batch_id, "batch_b")

    def test_committed_owner_is_never_displaced_by_challenger_advancing(self) -> None:
        """A confirmed owner keeps the driver even when the waiting batch later goes in-flight."""
        self.arbiter.submit("batch_hold", [DriverClaim("drv_66", "hold")])
        self.arbiter.mark_in_flight("batch_hold")
        self.arbiter.confirm("batch_hold")
        self.arbiter.submit("batch_late", [DriverClaim("drv_66", "late")])
        self.arbiter.mark_in_flight("batch_late")

        self.assertEqual(self.arbiter.owner_of("drv_66"), "batch_hold")
        plan = self.arbiter.plan()
        decision = [d for d in plan.deferred if d.driver_id == "drv_66"][0]
        self.assertEqual(decision.outcome, ClaimOutcome.BLOCKED_BY_COMMITTED_OWNER)

    def test_ownership_never_flip_flops_when_retracting_batch_advances(self) -> None:
        """A losing claim cannot win the driver back by advancing its own state later."""
        self.arbiter.submit("batch_1", [DriverClaim("drv_33", "one")])
        self.arbiter.mark_in_flight("batch_1")
        self.arbiter.submit("batch_2", [DriverClaim("drv_33", "two")])
        self.arbiter.confirm("batch_2")
        self.arbiter.mark_in_flight("batch_2")
        self.arbiter.confirm("batch_2")

        self.assertEqual(self.arbiter.owner_of("drv_33"), "batch_1")
        plan = self.arbiter.plan()
        decision = [d for d in plan.deferred if d.driver_id == "drv_33"][0]
        self.assertEqual(decision.batch_id, "batch_2")

    def test_resubmitting_holding_batch_cannot_add_a_driver(self) -> None:
        """A PENDING batch's driver set is frozen on first submit; resubmission cannot grow it."""
        self.arbiter.submit("batch_f", [DriverClaim("drv_1", "r1")])
        sneaky = self.arbiter.submit(
            "batch_f", [DriverClaim("drv_1", "r1"), DriverClaim("drv_2", "r2")]
        )
        self.assertFalse(sneaky.accepted)
        self.assertEqual(sneaky.error_code, "DRIVER_SET_FROZEN")
        self.assertEqual(self.arbiter.owner_of("drv_2"), None)
        plan = self.arbiter.plan()
        self.assertEqual([entry.driver_id for entry in plan.entries], ["drv_1"])

    def test_concurrent_simultaneous_submissions_never_double_book(self) -> None:
        """Two batches submitted from parallel threads still resolve to one owner per driver."""
        import threading

        barrier = threading.Barrier(2)
        results: dict[str, object] = {}
        errors: list[BaseException] = []

        def worker(batch_id: str, driver_id: str) -> None:
            try:
                barrier.wait(timeout=5)
                results[batch_id] = self.arbiter.submit(batch_id, [DriverClaim(driver_id, batch_id)])
            except BaseException as exc:  # pragma: no cover - surfaced via assertion below
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=("t_batch_1", "drv_shared")),
            threading.Thread(target=worker, args=("t_batch_2", "drv_shared")),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        plan = self.arbiter.plan()
        self.assertEqual([entry.driver_id for entry in plan.entries], ["drv_shared"])
        self.assertEqual(plan.publishable_driver_count, 1)
        owner = self.arbiter.owner_of("drv_shared")
        self.assertIn(owner, {"t_batch_1", "t_batch_2"})
        loser = "t_batch_2" if owner == "t_batch_1" else "t_batch_1"
        view = self.arbiter.batch(loser)
        assert view is not None
        self.assertEqual(list(view.waiting_driver_ids), ["drv_shared"])

    # ------------------------------------------------- failure and slot release

    def test_publishing_batch_voids_stale_claims_and_frees_peer(self) -> None:
        """Publishing A's roster leaves a driver owned by peer B exactly with B."""
        self.arbiter.submit(
            "batch_A", [DriverClaim("drv_a", "fa"), DriverClaim("drv_b", "fb")]
        )
        self.arbiter.submit("batch_B", [DriverClaim("drv_b", "k_b")])
        self.arbiter.mark_in_flight("batch_B")
        # B is dispatching first and owns drv_b; A only owns drv_a and waits for drv_b.
        self.assertEqual(self.arbiter.owner_of("drv_b"), "batch_B")
        self.arbiter.mark_in_flight("batch_A")
        self.arbiter.confirm("batch_A")

        published = self.arbiter.publish("batch_A")
        self.assertTrue(published.accepted)
        self.assertEqual([e.driver_id for e in published.roster.entries], ["drv_a"])
        # drv_b was only claimed by A but is owned by B, so publication must not touch it.
        self.assertEqual(self.arbiter.owner_of("drv_b"), "batch_B")
        plan = self.arbiter.plan()
        entries = [(e.driver_id, e.batch_id) for e in plan.entries]
        self.assertEqual(entries, [("drv_b", "batch_B")])
        # A's claim on drv_b is void now and must not appear as a deferred decision.
        self.assertEqual(
            [d.driver_id for d in plan.deferred if d.batch_id == "batch_A"], []
        )

    def test_failed_batch_releases_only_its_own_slots(self) -> None:
        """Failing one batch frees its drivers and leaves the other batch's driver occupied."""
        self.arbiter.submit(
            "batch_fail",
            [DriverClaim("drv_a", "fa"), DriverClaim("drv_b", "fb")],
        )
        self.arbiter.submit("batch_keep", [DriverClaim("drv_c", "kc")])
        self.arbiter.mark_in_flight("batch_fail")
        self.arbiter.mark_in_flight("batch_keep")

        result = self.arbiter.fail("batch_fail")
        self.assertTrue(result.accepted)
        self.assertEqual(result.batch.state, BatchState.FAILED)
        self.assertEqual(result.batch.active_driver_ids, ())
        self.assertEqual(self.arbiter.owner_of("drv_c"), "batch_keep")
        self.assertTrue(self.arbiter.batch("batch_keep").active_driver_ids)
        # drv_b was only claimed by the failed batch and is now free.
        plan = self.arbiter.plan()
        self.assertNotIn("drv_a", [entry.driver_id for entry in plan.entries])
        self.assertNotIn("drv_b", [entry.driver_id for entry in plan.entries])
        self.assertIn("drv_c", [entry.driver_id for entry in plan.entries])

    def test_failed_batch_slot_is_promoted_to_waiting_batch(self) -> None:
        """When the owner fails, its waiting challenger is promoted and owns the slot once."""
        self.arbiter.submit("batch_owner", [DriverClaim("drv_x", "o")])
        self.arbiter.mark_in_flight("batch_owner")
        self.arbiter.submit("batch_wait", [DriverClaim("drv_x", "w")])
        self.assertEqual(self.arbiter.owner_of("drv_x"), "batch_owner")

        released = self.arbiter.withdraw("batch_owner")
        self.assertTrue(released.accepted)
        self.assertEqual(self.arbiter.owner_of("drv_x"), "batch_wait")
        promoted = [p for p in released.promotions if p.driver_id == "drv_x"]
        self.assertEqual(promoted[0].outcome, ClaimOutcome.PROMOTED_AFTER_OWNER_RELEASE)
        plan = self.arbiter.plan()
        self.assertEqual([(e.driver_id, e.batch_id) for e in plan.entries], [("drv_x", "batch_wait")])

    def test_released_batch_keeps_slots_of_other_live_batch(self) -> None:
        """Withdrawing one batch never touches a driver that another batch still holds."""
        self.arbiter.submit("batch_a", [DriverClaim("drv_1", "r1"), DriverClaim("drv_2", "r2")])
        self.arbiter.submit("batch_b", [DriverClaim("drv_2", "r3"), DriverClaim("drv_3", "r4")])
        # batch_a owns drv_1, drv_2; batch_b owns drv_3 and waits for drv_2.
        self.assertEqual(self.arbiter.owner_of("drv_2"), "batch_a")
        self.arbiter.withdraw("batch_a")
        self.assertEqual(self.arbiter.owner_of("drv_2"), "batch_b")
        self.assertEqual(self.arbiter.owner_of("drv_3"), "batch_b")

    # ------------------------------------------------------------ failed retries

    def test_failed_batch_retry_cannot_allocate_new_slots(self) -> None:
        """A retry that adds a driver is refused wholesale and allocates nothing."""
        self.arbiter.submit("batch_r", [DriverClaim("drv_known", "k1")])
        self.arbiter.fail("batch_r")
        self.assertEqual(self.arbiter.batch("batch_r").state, BatchState.FAILED)

        retry = self.arbiter.submit(
            "batch_r",
            [DriverClaim("drv_known", "k1"), DriverClaim("drv_brand_new", "n1")],
        )
        self.assertFalse(retry.accepted)
        self.assertIn(ClaimOutcome.RETRY_NEW_DRIVER_BLOCKED, _outcomes(retry).values())
        self.assertEqual(self.arbiter.owner_of("drv_brand_new"), None)
        plan = self.arbiter.plan()
        self.assertEqual(plan.entries, ())
        self.assertEqual(self.arbiter.batch("batch_r").attempt, 1)

    def test_failed_batch_retry_within_original_quota_reclaims(self) -> None:
        """Re-running a failed batch with its original drivers reclaims only those slots."""
        self.arbiter.submit(
            "batch_r",
            [DriverClaim("drv_p", "p1"), DriverClaim("drv_q", "q1")],
        )
        self.arbiter.fail("batch_r")
        # Someone else takes drv_p while the failed batch is idle.
        self.arbiter.submit("batch_other", [DriverClaim("drv_p", "other")])
        self.arbiter.mark_in_flight("batch_other")

        retry = self.arbiter.submit(
            "batch_r",
            [DriverClaim("drv_p", "p1"), DriverClaim("drv_q", "q1")],
        )
        self.assertTrue(retry.accepted)
        view = self.arbiter.batch("batch_r")
        self.assertEqual(view.attempt, 2)
        # drv_p belongs to the other live batch; only drv_q is reclaimed.
        self.assertEqual(self.arbiter.owner_of("drv_p"), "batch_other")
        self.assertEqual(self.arbiter.owner_of("drv_q"), "batch_r")
        self.assertIn(ClaimOutcome.WAITING_FOR_PEER_ACK, _outcomes(retry).values())

    def test_failed_batch_retry_may_shrink_driver_set(self) -> None:
        """Re-running with a subset of the original drivers is allowed and allocates fewer slots."""
        self.arbiter.submit(
            "batch_r",
            [DriverClaim("drv_m", "m1"), DriverClaim("drv_n", "n1")],
        )
        self.arbiter.fail("batch_r")
        retry = self.arbiter.submit("batch_r", [DriverClaim("drv_m", "m1")])
        self.assertTrue(retry.accepted)
        plan = self.arbiter.plan()
        self.assertEqual([entry.driver_id for entry in plan.entries], ["drv_m"])

    def test_retry_does_not_get_a_second_slot_after_publication(self) -> None:
        """Once a roster is published, a retry of that batch cannot add or move any driver."""
        self.arbiter.submit("batch_pub", [DriverClaim("drv_z", "z1")])
        self.arbiter.mark_in_flight("batch_pub")
        published = self.arbiter.publish("batch_pub")
        self.assertTrue(published.accepted)

        retry = self.arbiter.submit("batch_pub", [DriverClaim("drv_z", "z1")])
        self.assertFalse(retry.accepted)
        self.assertEqual(retry.error_code, "PUBLISHED_ROSTER_IMMUTABLE")
        self.assertEqual(self.arbiter.published_owner_of("drv_z"), "batch_pub")

    # ------------------------------------------------ immutable published rosters

    def test_published_roster_cannot_be_changed_by_later_retry_or_withdraw(self) -> None:
        """Fail, withdraw, and retry after publication are all refused, snapshot unchanged."""
        self.arbiter.submit(
            "batch_p1",
            [DriverClaim("drv_d1", "r1"), DriverClaim("drv_d2", "r2")],
        )
        self.arbiter.mark_in_flight("batch_p1")
        self.arbiter.confirm("batch_p1")
        plan_before = self.arbiter.plan()
        published = self.arbiter.publish("batch_p1")
        self.assertTrue(published.accepted)
        checksum = published.roster.checksum

        self.assertFalse(self.arbiter.fail("batch_p1").accepted)
        self.assertFalse(self.arbiter.withdraw("batch_p1").accepted)
        self.assertFalse(self.arbiter.submit("batch_p1", [DriverClaim("drv_d1", "r1")]).accepted)
        again = self.arbiter.publish("batch_p1")
        self.assertTrue(again.accepted)
        self.assertEqual(again.roster.checksum, checksum)

        self.assertEqual([e.driver_id for e in published.roster.entries], ["drv_d1", "drv_d2"])
        self.assertEqual(len(self.arbiter.rosters()), 1)
        self.assertEqual(self.arbiter.published_owner_of("drv_d1"), "batch_p1")
        self.assertEqual(plan_before.publishable_driver_count, 2)

    def test_whole_plan_publication_lists_every_driver_exactly_once(self) -> None:
        """Publishing the whole adjacent pair freezes a roster with one row per driver."""
        self.arbiter.submit(
            "batch_1",
            [DriverClaim("drv_101", "a"), DriverClaim("drv_102", "b")],
        )
        self.arbiter.mark_in_flight("batch_1")
        self.arbiter.submit(
            "batch_2",
            [DriverClaim("drv_102", "c"), DriverClaim("drv_103", "d")],
        )
        self.arbiter.mark_in_flight("batch_2")
        self.arbiter.confirm("batch_2")

        published = self.arbiter.publish()
        self.assertTrue(published.accepted)
        roster = published.roster
        self.assertEqual([e.driver_id for e in roster.entries], ["drv_101", "drv_102", "drv_103"])
        self.assertEqual(roster.batch_ids, ("batch_1", "batch_2"))
        self.assertEqual(self.arbiter.batch("batch_1").state, BatchState.PUBLISHED)
        self.assertEqual(self.arbiter.batch("batch_2").state, BatchState.PUBLISHED)
        self.assertEqual(self.arbiter.plan().entries, ())

    def test_whole_plan_publication_does_not_freeze_pending_batches(self) -> None:
        """Whole-plan publication only freezes batches that have started dispatching."""
        self.arbiter.submit("batch_1", [DriverClaim("drv_101", "a")])
        self.arbiter.mark_in_flight("batch_1")
        self.arbiter.submit("batch_2", [DriverClaim("drv_102", "b")])  # still PENDING
        published = self.arbiter.publish()
        self.assertTrue(published.accepted)
        self.assertEqual([e.driver_id for e in published.roster.entries], ["drv_101"])
        self.assertEqual(self.arbiter.batch("batch_1").state, BatchState.PUBLISHED)
        self.assertEqual(self.arbiter.batch("batch_2").state, BatchState.PENDING)
        plan = self.arbiter.plan()
        self.assertEqual([(e.driver_id, e.batch_id) for e in plan.entries], [("drv_102", "batch_2")])

    def test_published_roster_survives_peer_failure(self) -> None:
        """A later failure of a peer batch cannot alter an already published roster."""
        self.arbiter.submit("batch_r1", [DriverClaim("drv_k1", "x")])
        self.arbiter.mark_in_flight("batch_r1")
        self.arbiter.submit("batch_r2", [DriverClaim("drv_k2", "y")])
        self.arbiter.mark_in_flight("batch_r2")
        self.arbiter.confirm("batch_r2")

        roster = self.arbiter.publish("batch_r2").roster
        self.assertEqual([e.driver_id for e in roster.entries], ["drv_k2"])

        self.arbiter.fail("batch_r1")
        self.assertEqual(len(self.arbiter.rosters()), 1)
        self.assertEqual(self.arbiter.rosters()[0].checksum, roster.checksum)
        self.assertEqual([e.driver_id for e in self.arbiter.rosters()[0].entries], ["drv_k2"])

    def test_publishing_only_pending_batch_is_refused(self) -> None:
        """A batch that has not started dispatching cannot freeze a roster yet."""
        self.arbiter.submit("batch_idle", [DriverClaim("drv_i", "i")])
        result = self.arbiter.publish("batch_idle")
        self.assertFalse(result.accepted)
        self.assertEqual(result.error_code, "BATCH_NOT_DISPATCHING")

    def test_snapshot_restore_does_not_duplicate_slots(self) -> None:
        """A restarted arbiter that reloads a snapshot never re-allocates a claimed or published slot."""
        self.arbiter.submit("A", [DriverClaim("d1", "a1"), DriverClaim("d2", "a2")])
        self.arbiter.mark_in_flight("A")
        self.arbiter.submit("B", [DriverClaim("d2", "b2"), DriverClaim("d3", "b3")])
        self.arbiter.mark_in_flight("B")
        self.arbiter.confirm("A")
        published = self.arbiter.publish("A")
        self.assertTrue(published.accepted)
        snap = self.arbiter.snapshot()

        restored = DispatchRosterArbiterService()
        restored.restore(snap)
        self.assertEqual(restored.owner_of("d1"), "A")
        self.assertEqual(restored.published_owner_of("d1"), "A")
        self.assertEqual(len(restored.rosters()), 1)

        # A retry of the published batch is still refused after restore.
        retry = restored.submit("A", [DriverClaim("d1", "a1")])
        self.assertFalse(retry.accepted)
        # A brand-new batch cannot take the already dispatched driver.
        fresh = restored.submit("C", [DriverClaim("d1", "c1")])
        decision = [d for d in fresh.decisions if d.driver_id == "d1" and d.batch_id == "C"][0]
        self.assertEqual(decision.outcome, ClaimOutcome.BLOCKED_BY_PUBLISHED_ROSTER)
        self.assertEqual(restored.owner_of("d1"), "A")
        plan = restored.plan()
        drivers = [entry.driver_id for entry in plan.entries]
        self.assertEqual(len(drivers), len(set(drivers)))
        self.assertNotIn("d1", drivers)

    # ------------------------------------------------------ existing entry wiring

    def test_adjacent_pair_uses_existing_packing_entry(self) -> None:
        """Driver claims are read straight from the existing packed batch, no new entry invented."""
        zones = _zones()
        packed_a = _packed_batch("batch_pack_a", [("drv_aa", "r_aa"), ("drv_ab", "r_ab")], zones)
        packed_b = _packed_batch("batch_pack_b", [("drv_ab", "r_ba"), ("drv_ac", "r_ac")], zones)

        first = self.arbiter.submit_packed_batch("batch_pack_a", packed_a)
        second = self.arbiter.submit_packed_batch("batch_pack_b", packed_b)
        self.assertTrue(first.accepted)
        self.assertTrue(second.accepted)

        plan = self.arbiter.plan()
        drivers = [e.driver_id for e in plan.entries]
        self.assertEqual(sorted(drivers), ["drv_aa", "drv_ab", "drv_ac"])
        self.assertEqual(self.arbiter.owner_of("drv_ab"), "batch_pack_a")
        # Scores come from the packed items, so the claim is auditable back to the batch.
        score_by_driver = {e.driver_id: e.dispatch_score for e in plan.entries}
        for item in packed_a.items:
            if item.driver_id in score_by_driver and item.driver_id != "drv_ab":
                self.assertEqual(score_by_driver[item.driver_id], item.dispatch_score)


if __name__ == "__main__":
    unittest.main()
