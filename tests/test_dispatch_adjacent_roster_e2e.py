"""End-to-end tests for the adjacent dispatch batch roster flow (packing -> arbitration -> publication)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ride_eta_features.api import ApiContext, dispatch
from ride_eta_features.core.watermark_wal_db import WatermarkWalStore, load_policy, project_root_dir
from ride_eta_features.dispatch_roster_arbiter.contracts import BatchState, ClaimOutcome, DriverClaim
from ride_eta_features.ride_feature_lineage.service import RideFeatureLineageService


class TestAdjacentRosterFlow(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "roster.sqlite3")
        self.store = WatermarkWalStore(self.db_path)
        self.service = RideFeatureLineageService(store=self.store, policy=load_policy())

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def _sample(self, name: str) -> dict:
        return json.loads((project_root_dir() / "sample_data" / name).read_text(encoding="utf-8"))

    def test_adjacent_pair_packing_produces_single_owner_roster(self) -> None:
        """Two adjacent batches packed via the existing entry yield one slot per driver."""
        doc = self._sample("dispatch_adjacent_batches.json")
        batch_requests = [(b["batch_id"], b["requests"]) for b in doc["batches"]]
        result = self.service.pack_adjacent_batches(
            stream_payload=self._sample("trip_stream_normal.json"),
            priors_payload=self._sample("zone_historical_priors.json"),
            versions_payload=self._sample("transform_versions.json"),
            batch_requests=batch_requests,
        )
        self.assertEqual(set(result["packed_batches"]), {"req_batch_peak_A", "req_batch_peak_B"})
        plan = result["roster_plan"]
        entries = plan["entries"]
        drivers = [entry["driver_id"] for entry in entries]
        self.assertEqual(len(drivers), len(set(drivers)))
        # drv_2001 is claimed by both batches but only appears once, under batch A.
        owners = {entry["driver_id"]: entry["batch_id"] for entry in entries}
        self.assertEqual(owners["drv_2001"], "req_batch_peak_A")
        deferred = [(d["driver_id"], d["batch_id"], d["outcome"]) for d in plan["deferred"]]
        self.assertIn(("drv_2001", "req_batch_peak_B", "WAITING_FOR_PEER_RELEASE"), deferred)

    def test_evening_peak_lifecycle_publishes_one_immutable_roster(self) -> None:
        """Full lifecycle: submit both, dispatch A, publish, fail A is refused, B keeps its own slot."""
        arb = self.service.roster_arbiter
        result_a = arb.submit(
            "peak_A",
            [DriverClaim("drv_1001", "a1"), DriverClaim("drv_2001", "a2")],
        )
        result_b = arb.submit(
            "peak_B",
            [DriverClaim("drv_2001", "b1"), DriverClaim("drv_5001", "b2")],
        )
        self.assertTrue(result_a.accepted and result_b.accepted)
        self.assertIn(ClaimOutcome.WAITING_FOR_PEER_RELEASE, _outcome_values(result_b))

        arb.mark_in_flight("peak_A")
        arb.mark_in_flight("peak_B")
        arb.confirm("peak_A")
        published = arb.publish()
        self.assertTrue(published.accepted)
        drivers = [(e.driver_id, e.batch_id) for e in published.roster.entries]
        self.assertEqual(
            drivers,
            [("drv_1001", "peak_A"), ("drv_2001", "peak_A"), ("drv_5001", "peak_B")],
        )
        self.assertEqual(arb.batch("peak_A").state, BatchState.PUBLISHED)
        self.assertEqual(arb.batch("peak_B").state, BatchState.PUBLISHED)

        self.assertFalse(arb.fail("peak_A").accepted)
        self.assertFalse(arb.withdraw("peak_A").accepted)
        self.assertFalse(arb.submit("peak_A", [DriverClaim("drv_1001", "a1")]).accepted)
        self.assertEqual(arb.rosters()[0].checksum, published.roster.checksum)
        self.assertEqual(len(arb.rosters()), 1)

    def test_api_roster_endpoints_round_trip(self) -> None:
        """HTTP API exposes claim / transition / publish / roster endpoints end to end."""
        ctx = ApiContext(db_path=self.db_path, export_dir=str(Path(self.tmpdir.name) / "exports"))
        try:
            code, body = dispatch(
                "POST",
                "/api/dispatch/adjacent-pair",
                payload={"batches": [
                    {"batch_id": "A", "requests": self._sample("dispatch_adjacent_batches.json")["batches"][0]["requests"]},
                    {"batch_id": "B", "requests": self._sample("dispatch_adjacent_batches.json")["batches"][1]["requests"]},
                ]},
                context=ctx,
            )
            self.assertEqual(code, 200)
            self.assertEqual(body["roster_plan"]["publishable_driver_count"], 3)

            code, transitions = dispatch(
                "POST",
                "/api/dispatch/transition",
                payload={"batch_id": "A", "action": "in_flight"},
                context=ctx,
            )
            self.assertEqual(code, 200)
            self.assertEqual(transitions["batch"]["state"], "IN_FLIGHT")

            # Both batches are dispatching, so publishing freezes both owned rosters.
            for batch_id in ("A", "B"):
                code, _ = dispatch(
                    "POST",
                    "/api/dispatch/transition",
                    payload={"batch_id": batch_id, "action": "in_flight"},
                    context=ctx,
                )
                self.assertEqual(code, 200)

            code, published = dispatch(
                "POST", "/api/dispatch/publish", payload={}, context=ctx
            )
            self.assertEqual(code, 200)
            self.assertTrue(published["accepted"])
            self.assertEqual(len(published["roster"]["entries"]), 3)

            code, conflict = dispatch(
                "POST",
                "/api/dispatch/transition",
                payload={"batch_id": "A", "action": "withdraw"},
                context=ctx,
            )
            self.assertEqual(code, 409)
            self.assertEqual(conflict["error_code"], "PUBLISHED_ROSTER_IMMUTABLE")

            code, rosters = dispatch("GET", "/api/dispatch/rosters", context=ctx)
            self.assertEqual(code, 200)
            self.assertEqual(rosters["count"], 1)
            self.assertEqual(rosters["rosters"][0]["checksum"], published["roster"]["checksum"])

            code, plan = dispatch("GET", "/api/dispatch/roster", context=ctx)
            self.assertEqual(code, 200)
            self.assertEqual(plan["entries"], [])
        finally:
            ctx.close()


def _outcome_values(result) -> list[str]:
    return [decision.outcome.value for decision in result.decisions]


if __name__ == "__main__":
    unittest.main()
