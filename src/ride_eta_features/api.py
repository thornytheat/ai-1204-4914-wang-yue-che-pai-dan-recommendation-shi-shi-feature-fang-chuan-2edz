"""Pure stdlib ThreadingHTTPServer API and testable dispatch router for ride_eta_features."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from ride_eta_features.core.watermark_wal_db import (
    WatermarkWalStore,
    load_policy,
    project_root_dir,
)
from ride_eta_features.ride_feature_lineage.service import RideFeatureLineageService
from ride_eta_features.transform_ver_router.contracts import DagCycleError, VersionConflictError

ROUTE_TABLE: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness and SQLite WAL status check"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "GET", "path": "/api/watermarks", "summary": "List persisted zone watermarks"},
    {"method": "POST", "path": "/api/watermark/gate", "summary": "Gate trip telemetry stream against cutoff window"},
    {"method": "GET", "path": "/api/quarantine", "summary": "Query quarantined late or leaking pings"},
    {"method": "GET", "path": "/api/versions", "summary": "List registered feature transform versions"},
    {"method": "POST", "path": "/api/versions/register", "summary": "Publish feature transform version with overlap check"},
    {"method": "POST", "path": "/api/versions/update-params", "summary": "Update version params and invalidate stale cache"},
    {"method": "POST", "path": "/api/features/encode", "summary": "Compute Welford rolling zone supply features"},
    {"method": "POST", "path": "/api/features/backfill", "summary": "Backfill timed-out/OOD zones with calibrated priors"},
    {"method": "POST", "path": "/api/dispatch/pack", "summary": "Pack dispatch feature batch with invariance audit"},
    {"method": "POST", "path": "/api/dispatch/adjacent-pair", "summary": "Pack two adjacent dispatch batches and arbitrate driver slots"},
    {"method": "POST", "path": "/api/dispatch/claim", "summary": "Submit or retry one dispatch batch's candidate drivers"},
    {"method": "POST", "path": "/api/dispatch/transition", "summary": "Advance, fail, or withdraw a dispatch batch state"},
    {"method": "POST", "path": "/api/dispatch/publish", "summary": "Freeze a batch's driver roster into an immutable snapshot"},
    {"method": "GET", "path": "/api/dispatch/roster", "summary": "Read the publishable driver roster plan"},
    {"method": "GET", "path": "/api/dispatch/rosters", "summary": "List immutable published driver rosters"},
    {"method": "POST", "path": "/api/pipeline/run", "summary": "Execute full M1-M7 feature pipeline and record lineage"},
    {"method": "GET", "path": "/api/lineage/runs", "summary": "List persisted feature lineage runs"},
]


def _default_sample_json(filename: str) -> dict[str, Any]:
    path = project_root_dir() / "sample_data" / filename
    return json.loads(path.read_text(encoding="utf-8"))


class ApiContext:
    """Shared thread-safe runtime context holding SQLite WAL store and lineage service."""

    def __init__(self, db_path: str | None = None, export_dir: str | None = None) -> None:
        resolved_db = db_path or os.environ.get("RIDE_FEATURES_DB") or ":memory:"
        self.store = WatermarkWalStore(resolved_db)
        self.policy = load_policy()
        self.service = RideFeatureLineageService(store=self.store, policy=self.policy)
        self.export_dir = export_dir or os.environ.get("RIDE_FEATURES_EXPORT_DIR")

    def close(self) -> None:
        self.store.close()


_DEFAULT_CONTEXT: ApiContext | None = None


def _get_default_context() -> ApiContext:
    global _DEFAULT_CONTEXT
    if _DEFAULT_CONTEXT is None:
        _DEFAULT_CONTEXT = ApiContext(db_path=":memory:")
    return _DEFAULT_CONTEXT


def dispatch(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    context: ApiContext | None = None,
) -> tuple[int, dict[str, Any]]:
    """Pure in-process HTTP request dispatcher returning (status_code, json_body)."""
    ctx = context if context is not None else _get_default_context()
    verb = method.upper().strip()
    parsed = urlparse(path)
    route = parsed.path.rstrip("/") or "/"
    query = parse_qs(parsed.query)
    body = payload if isinstance(payload, dict) else {}

    try:
        if verb == "GET" and route == "/healthz":
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "ride_eta_features",
                "journal_mode": ctx.store.journal_mode(),
                "tables": ctx.store.table_counts(),
            }

        if verb == "GET" and route == "/routes":
            return HTTPStatus.OK, {"routes": ROUTE_TABLE}

        if verb == "GET" and route == "/api/watermarks":
            return HTTPStatus.OK, {"watermarks": ctx.service.watermark_gate.get_watermarks()}

        if verb == "POST" and route == "/api/watermark/gate":
            if "request_cutoff_ts" not in body or "events" not in body:
                return HTTPStatus.BAD_REQUEST, {"error": "Missing required fields: request_cutoff_ts, events"}
            gate_res = ctx.service.watermark_gate.gate_stream(
                events=body["events"],
                request_cutoff_ts=float(body["request_cutoff_ts"]),
                window_sec=float(body.get("window_sec", 300.0)),
                allowed_lateness_sec=float(body.get("allowed_lateness_sec", 45.0)),
                initial_watermarks=body.get("initial_watermarks"),
                persist_watermark=bool(body.get("persist_watermark", True)),
            )
            iso_report = ctx.service.isolator.quarantine_from_gate(gate_res)
            return HTTPStatus.OK, {
                "gate": gate_res.summary_dict(),
                "quarantine": iso_report.to_dict(),
            }

        if verb == "GET" and route == "/api/quarantine":
            zone_id = query.get("zone_id", [None])[0]
            reason = query.get("reason_code", [None])[0]
            limit = int(query.get("limit", ["100"])[0])
            rows = ctx.service.isolator.list_quarantined(zone_id=zone_id, reason_code=reason, limit=limit)
            return HTTPStatus.OK, {
                "count": len(rows),
                "reason_breakdown": ctx.service.isolator.reason_breakdown(),
                "records": rows,
            }

        if verb == "GET" and route == "/api/versions":
            family = query.get("family", [None])[0]
            return HTTPStatus.OK, {"versions": ctx.service.version_router.list_versions(family=family)}

        if verb == "POST" and route == "/api/versions/register":
            if "version" not in body and "version_id" not in body:
                return HTTPStatus.BAD_REQUEST, {"error": "Missing transform version payload."}
            spec_raw = body.get("version", body)
            if "dag_edges" in body and body["dag_edges"] is not None:
                ctx.service.version_router.validate_transform_dag(body["dag_edges"], raise_on_cycle=True)
            outcome = ctx.service.version_router.register_version(
                spec_raw,
                reject_overlap=bool(body.get("reject_overlap", True)),
            )
            status_code = HTTPStatus.OK if outcome.accepted else HTTPStatus.CONFLICT
            return status_code, outcome.to_dict()

        if verb == "POST" and route == "/api/versions/update-params":
            if "version_id" not in body or "params" not in body:
                return HTTPStatus.BAD_REQUEST, {"error": "Missing required fields: version_id, params"}
            outcome = ctx.service.version_router.update_params(
                version_id=str(body["version_id"]),
                new_params=dict(body["params"]),
            )
            return HTTPStatus.OK, outcome.to_dict()

        if verb == "POST" and route == "/api/features/encode":
            stream = body.get("stream") or _default_sample_json("trip_stream_normal.json")
            priors = body.get("priors") or _default_sample_json("zone_historical_priors.json")
            versions = body.get("versions") or _default_sample_json("transform_versions.json")
            ctx.service.version_router.register_catalog(
                versions=versions.get("versions", []),
                dag_edges=versions.get("dag_edges"),
            )
            cutoff = float(stream["request_cutoff_ts"])
            active_ver = ctx.service.version_router.resolve_active(at_ts=cutoff)
            if active_ver is None:
                return HTTPStatus.BAD_REQUEST, {"error": f"No active transform version at {cutoff}"}
            gate_res = ctx.service.watermark_gate.gate_stream(
                events=stream.get("events", []),
                request_cutoff_ts=cutoff,
                window_sec=float(stream.get("window_sec", 300.0)),
                allowed_lateness_sec=float(stream.get("allowed_lateness_sec", 45.0)),
                initial_watermarks=stream.get("initial_watermarks"),
            )
            encoded = ctx.service.supply_encoder.encode_from_gate(
                gate_result=gate_res,
                version=active_ver,
                target_zones=body.get("target_zones", []),
                zone_to_district=priors.get("zone_to_district", {}),
            )
            return HTTPStatus.OK, encoded.to_dict()

        if verb == "POST" and route == "/api/features/backfill":
            stream = body.get("stream") or _default_sample_json("trip_stream_degraded.json")
            priors = body.get("priors") or _default_sample_json("zone_historical_priors.json")
            versions = body.get("versions") or _default_sample_json("transform_versions.json")
            res = ctx.service.execute_pipeline(
                stream_payload=stream,
                priors_payload=priors,
                versions_payload=versions,
                requests_payload=[],
                batch_id="backfill_only",
            )
            return HTTPStatus.OK, res.backfill_summary

        if verb == "POST" and route == "/api/dispatch/pack":
            stream = body.get("stream") or _default_sample_json("trip_stream_normal.json")
            priors = body.get("priors") or _default_sample_json("zone_historical_priors.json")
            versions = body.get("versions") or _default_sample_json("transform_versions.json")
            requests_list = body.get("requests")
            if requests_list is None:
                requests_list = _default_sample_json("dispatch_requests.json")["requests"]
            res = ctx.service.execute_pipeline(
                stream_payload=stream,
                priors_payload=priors,
                versions_payload=versions,
                requests_payload=requests_list,
                batch_id=str(body.get("batch_id", "api_dispatch_batch")),
            )
            return HTTPStatus.OK, {
                "packed_batch": res.packed_batch,
                "invariance_audit": res.invariance_audit,
            }

        if verb == "POST" and route == "/api/dispatch/adjacent-pair":
            stream = body.get("stream") or _default_sample_json("trip_stream_normal.json")
            priors = body.get("priors") or _default_sample_json("zone_historical_priors.json")
            versions = body.get("versions") or _default_sample_json("transform_versions.json")
            batches = body.get("batches")
            if batches is None:
                raise ValueError("Missing required field: batches (list of {batch_id, requests}).")
            batch_requests = []
            for entry in batches:
                if not isinstance(entry, dict) or "batch_id" not in entry:
                    raise ValueError("Each batch entry must contain batch_id and requests.")
                batch_requests.append((str(entry["batch_id"]), entry.get("requests") or []))
            result = ctx.service.pack_adjacent_batches(
                stream_payload=stream,
                priors_payload=priors,
                versions_payload=versions,
                batch_requests=batch_requests,
            )
            return HTTPStatus.OK, result

        if verb == "POST" and route == "/api/dispatch/claim":
            if "batch_id" not in body:
                return HTTPStatus.BAD_REQUEST, {"error": "Missing required field: batch_id"}
            claims = body.get("claims")
            packed_batch = body.get("packed_batch")
            if claims is None and packed_batch is None:
                return HTTPStatus.BAD_REQUEST, {"error": "Missing required field: claims or packed_batch"}
            result = ctx.service.submit_batch(
                str(body["batch_id"]),
                claims if claims is not None else packed_batch,
                submission_seq=body.get("submission_seq"),
            )
            status_code = HTTPStatus.OK if result.accepted else HTTPStatus.CONFLICT
            return status_code, result.to_dict()

        if verb == "POST" and route == "/api/dispatch/transition":
            if "batch_id" not in body or "action" not in body:
                return HTTPStatus.BAD_REQUEST, {"error": "Missing required fields: batch_id, action"}
            batch_id = str(body["batch_id"])
            action = str(body["action"]).lower()
            reason = str(body.get("reason", ""))
            if action == "in_flight":
                result = ctx.service.mark_batch_in_flight(batch_id)
            elif action == "confirm":
                result = ctx.service.confirm_batch(batch_id)
            elif action == "fail":
                result = ctx.service.fail_batch(batch_id, reason=reason or "BATCH_FAILED")
            elif action == "withdraw":
                result = ctx.service.withdraw_batch(batch_id, reason=reason or "BATCH_WITHDRAWN")
            else:
                return HTTPStatus.BAD_REQUEST, {"error": f"Unknown transition action: {action}"}
            status_code = HTTPStatus.OK if result.accepted else HTTPStatus.CONFLICT
            return status_code, result.to_dict()

        if verb == "POST" and route == "/api/dispatch/publish":
            # batch_id is optional: omitted means "publish the whole current plan".
            result = ctx.service.publish_batch_roster(
                str(body["batch_id"]) if body.get("batch_id") is not None else None,
            )
            status_code = HTTPStatus.OK if result.accepted else HTTPStatus.CONFLICT
            return status_code, result.to_dict()

        if verb == "GET" and route == "/api/dispatch/roster":
            return HTTPStatus.OK, ctx.service.roster_plan().to_dict()

        if verb == "GET" and route == "/api/dispatch/rosters":
            rosters = ctx.service.list_published_rosters()
            return HTTPStatus.OK, {
                "count": len(rosters),
                "rosters": [roster.to_dict() for roster in rosters],
            }

        if verb == "POST" and route == "/api/pipeline/run":
            mode = str(body.get("mode", "normal"))
            default_stream = "trip_stream_degraded.json" if mode == "degraded" else "trip_stream_normal.json"
            stream = body.get("stream") or _default_sample_json(default_stream)
            priors = body.get("priors") or _default_sample_json("zone_historical_priors.json")
            versions = body.get("versions") or _default_sample_json("transform_versions.json")
            requests_list = body.get("requests")
            if requests_list is None:
                requests_list = _default_sample_json("dispatch_requests.json")["requests"]
            res = ctx.service.execute_pipeline(
                stream_payload=stream,
                priors_payload=priors,
                versions_payload=versions,
                requests_payload=requests_list,
                batch_id=str(body.get("batch_id", f"pipeline_{mode}")),
                export_dir=body.get("export_dir", ctx.export_dir),
            )
            return HTTPStatus.OK, res.to_dict()

        if verb == "GET" and route == "/api/lineage/runs":
            run_id = query.get("run_id", [None])[0]
            if run_id:
                run = ctx.service.get_run(run_id)
                if run is None:
                    return HTTPStatus.NOT_FOUND, {"error": f"Run not found: {run_id}"}
                return HTTPStatus.OK, {"run": run}
            limit = int(query.get("limit", ["25"])[0])
            runs = ctx.service.list_runs(limit=limit)
            return HTTPStatus.OK, {"count": len(runs), "runs": runs}

        return HTTPStatus.NOT_FOUND, {"error": f"Route not found: {verb} {route}"}
    except (VersionConflictError, DagCycleError) as exc:
        return HTTPStatus.CONFLICT, {"error": str(exc)}
    except (ValueError, KeyError) as exc:
        return HTTPStatus.BAD_REQUEST, {"error": str(exc)}


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | None = None,
    export_dir: str | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to a dedicated ApiContext."""
    context = ApiContext(db_path=db_path, export_dir=export_dir)

    class RideFeatureHandler(BaseHTTPRequestHandler):
        def _write_json(self, status_code: int, data: dict[str, Any]) -> None:
            raw = (json.dumps(data, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any] | None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return None
            return parsed if isinstance(parsed, dict) else None

        def do_GET(self) -> None:
            status_code, data = dispatch("GET", self.path, payload=None, context=context)
            self._write_json(status_code, data)

        def do_POST(self) -> None:
            parsed = self._read_json_body()
            if parsed is None:
                self._write_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON object request body."})
                return
            status_code, data = dispatch("POST", self.path, payload=parsed, context=context)
            self._write_json(status_code, data)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, int(port)), RideFeatureHandler)
    server.api_context = context  # type: ignore[attr-defined]
    return server


def main() -> int:
    host = os.environ.get("RIDE_FEATURES_HOST", "0.0.0.0")
    port = int(os.environ.get("RIDE_FEATURES_PORT", "8000"))
    db_path = os.environ.get("RIDE_FEATURES_DB", "/tmp/ride_eta_features.sqlite3")
    export_dir = os.environ.get("RIDE_FEATURES_EXPORT_DIR", "/tmp/ride_eta_exports")
    server = create_server(host=host, port=port, db_path=db_path, export_dir=export_dir)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.api_context.close()  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
