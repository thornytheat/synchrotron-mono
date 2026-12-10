"""Stdlib ThreadingHTTPServer REST API for synchrotron monochromator alignment."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from synchrotron_mono.beamline_packets import (
    CrystalTelemetryFrame,
    PacketSliceRequest,
    PacketValidationError,
)
from synchrotron_mono.optics_wal_ledger import (
    IdempotencyConflictError,
    LedgerNotFoundError,
    OptimisticConcurrencyError,
)
from synchrotron_mono.photon_drift_fence import StaleOpticsVersionError
from synchrotron_mono.piezo_grad_sched import OpticsVersionMismatchError
from synchrotron_mono.pipeline import MonochromatorPipeline


ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service and WAL health probe"},
    {"method": "GET", "path": "/routes", "description": "List available API routes"},
    {"method": "POST", "path": "/api/v1/beamline/commit", "description": "Commit idempotent calibration batch"},
    {"method": "GET", "path": "/api/v1/beamline/revisions", "description": "Query WAL revisions and quarantine audit"},
    {"method": "GET", "path": "/api/v1/beamline/field-scope", "description": "Query learned field-condition profile and protection scope events"},
    {"method": "POST", "path": "/api/v1/beamline/rollback", "description": "Roll back optics version and fence workers"},
    {"method": "POST", "path": "/api/v1/beamline/retract", "description": "Retract late mirror batch and recompute"},
)


class BeamlineRouter:
    """Pure HTTP route dispatcher decoupling API logic from socket transport."""

    def __init__(self, pipeline: MonochromatorPipeline) -> None:
        self._pipeline = pipeline

    def _parse_json(self, body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PacketValidationError(f"invalid JSON payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise PacketValidationError("JSON body must be an object")
        return parsed

    def dispatch(self, method: str, raw_path: str, body: bytes = b"") -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper = method.upper()

        try:
            if upper == "GET" and path == "/healthz":
                return HTTPStatus.OK, {
                    "status": "ok", "service": "synchrotron_mono",
                    "db_path": self._pipeline.ledger.db_path,
                    "journal_mode": self._pipeline.ledger.get_journal_mode(),
                }
            if upper == "GET" and path == "/routes":
                return HTTPStatus.OK, {"service": "synchrotron_mono", "routes": list(ROUTE_TABLE)}
            if upper == "GET" and path == "/api/v1/beamline/revisions":
                vals = query.get("beamline_id")
                if not vals or not vals[0].strip():
                    raise PacketValidationError("query parameter beamline_id is required")
                return HTTPStatus.OK, self._pipeline.get_revisions(vals[0].strip())
            if upper == "GET" and path == "/api/v1/beamline/field-scope":
                vals = query.get("beamline_id")
                if not vals or not vals[0].strip():
                    raise PacketValidationError("query parameter beamline_id is required")
                return HTTPStatus.OK, self._pipeline.field_scope_snapshot(vals[0].strip())
            if upper == "POST" and path == "/api/v1/beamline/commit":
                return self._handle_commit(self._parse_json(body))
            if upper == "POST" and path == "/api/v1/beamline/rollback":
                return self._handle_rollback(self._parse_json(body))
            if upper == "POST" and path == "/api/v1/beamline/retract":
                return self._handle_retract(self._parse_json(body))
            return HTTPStatus.NOT_FOUND, {"error": "route_not_found", "method": upper, "path": path}
        except LedgerNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "not_found", "detail": str(exc)}
        except (PacketValidationError, ValueError, KeyError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "validation_error", "detail": str(exc)}
        except (
            OptimisticConcurrencyError, IdempotencyConflictError,
            OpticsVersionMismatchError, StaleOpticsVersionError,
        ) as exc:
            return HTTPStatus.CONFLICT, {"error": "version_or_idempotency_conflict", "detail": str(exc)}

    def _handle_commit(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        for required in ("beamline_id", "batch_key", "cutoff_cycle_ns", "frames"):
            if required not in payload:
                raise PacketValidationError(f"missing field: {required}")
        if not isinstance(payload["frames"], list):
            raise PacketValidationError("frames must be a JSON array")
        frames = tuple(CrystalTelemetryFrame.from_dict(item) for item in payload["frames"])
        field_profile = payload.get("field_profile")
        if field_profile is not None and not isinstance(field_profile, dict):
            raise PacketValidationError("field_profile must be a JSON object")
        req = PacketSliceRequest(
            str(payload["beamline_id"]), str(payload["batch_key"]),
            int(payload["cutoff_cycle_ns"]), frames, int(payload.get("expected_optics_version", 0)),
        )
        res = self._pipeline.commit_batch(
            req,
            microbatch_size=int(payload.get("microbatch_size", 4)),
            strict_version=bool(payload.get("strict_version", False)),
            field_profile=field_profile,
        )
        return (HTTPStatus.OK if res["idempotent_replay"] else HTTPStatus.CREATED), res

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "beamline_id" not in payload or "target_version" not in payload:
            raise PacketValidationError("beamline_id and target_version are required")
        return HTTPStatus.OK, self._pipeline.rollback_beamline(str(payload["beamline_id"]), int(payload["target_version"]))

    def _handle_retract(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "beamline_id" not in payload or "batch_key" not in payload:
            raise PacketValidationError("beamline_id and batch_key are required")
        return HTTPStatus.OK, self._pipeline.retract_batch(str(payload["beamline_id"]), str(payload["batch_key"]))


class MonochromatorHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], router: BeamlineRouter) -> None:
        self.router = router
        super().__init__(server_address, _MonochromatorRequestHandler)


class _MonochromatorRequestHandler(BaseHTTPRequestHandler):
    server: MonochromatorHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(int(status_code))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _handle_any(self, method: str) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else b""
        status, payload = self.server.router.dispatch(method, self.path, body)
        self._send_json(status, payload)

    def do_GET(self) -> None:
        self._handle_any("GET")

    def do_POST(self) -> None:
        self._handle_any("POST")


def create_http_server(
    pipeline: MonochromatorPipeline,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> MonochromatorHTTPServer:
    return MonochromatorHTTPServer((host, port), BeamlineRouter(pipeline))
