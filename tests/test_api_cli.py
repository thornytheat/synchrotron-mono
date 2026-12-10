"""Tests for HTTP router, ThreadingHTTPServer smoke test, and CLI subcommands."""

from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen

from synchrotron_mono.cli import run_cli
from synchrotron_mono.http_api import BeamlineRouter, create_http_server
from synchrotron_mono.pipeline import MonochromatorPipeline


SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = MonochromatorPipeline(db_path=":memory:")
        self.router = BeamlineRouter(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_router_healthz_and_routes(self) -> None:
        status, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["service"], "synchrotron_mono")

        r_status, routes_doc = self.router.dispatch("GET", "/routes")
        self.assertEqual(r_status, 200)
        paths = {entry["path"] for entry in routes_doc["routes"]}
        self.assertIn("/api/v1/beamline/commit", paths)
        self.assertIn("/api/v1/beamline/revisions", paths)
        self.assertIn("/api/v1/beamline/rollback", paths)
        self.assertIn("/api/v1/beamline/retract", paths)

    def test_router_commit_revisions_retract_and_rollback_lifecycle(self) -> None:
        sample_payload = json.loads((SAMPLE_DIR / "bl07_crystal_scan.json").read_text("utf-8"))
        body = json.dumps(sample_payload).encode("utf-8")

        st1, res1 = self.router.dispatch("POST", "/api/v1/beamline/commit", body)
        self.assertEqual(st1, 201)
        self.assertEqual(res1["optics_version"], 1)
        self.assertEqual(res1["excluded_future_count"], 1)
        self.assertEqual(res1["excluded_masked_count"], 1)

        # Idempotent replay returns 200 OK without incrementing version.
        st_rep, res_rep = self.router.dispatch("POST", "/api/v1/beamline/commit", body)
        self.assertEqual(st_rep, 200)
        self.assertTrue(res_rep["idempotent_replay"])

        st_rev, rev_doc = self.router.dispatch(
            "GET",
            "/api/v1/beamline/revisions?beamline_id=BL07-DCM",
        )
        self.assertEqual(st_rev, 200)
        self.assertEqual(rev_doc["current_optics_version"], 1)

        st_ret, ret_doc = self.router.dispatch(
            "POST",
            "/api/v1/beamline/retract",
            json.dumps({"beamline_id": "BL07-DCM", "batch_key": "bl07-cycle-1001"}).encode("utf-8"),
        )
        self.assertEqual(st_ret, 200)
        self.assertEqual(ret_doc["new_optics_version"], 2)

        st_rb, rb_doc = self.router.dispatch(
            "POST",
            "/api/v1/beamline/rollback",
            json.dumps({"beamline_id": "BL07-DCM", "target_version": 0}).encode("utf-8"),
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb_doc["new_optics_version"], 3)

    def test_router_validation_not_found_and_conflict_errors(self) -> None:
        st_nf, _ = self.router.dispatch("GET", "/unknown/path")
        self.assertEqual(st_nf, 404)

        st_bad, _ = self.router.dispatch("POST", "/api/v1/beamline/commit", b"{bad-json")
        self.assertEqual(st_bad, 400)

        st_missing, _ = self.router.dispatch("GET", "/api/v1/beamline/revisions")
        self.assertEqual(st_missing, 400)

        st_rb_nf, _ = self.router.dispatch(
            "POST",
            "/api/v1/beamline/rollback",
            json.dumps({"beamline_id": "UNKNOWN", "target_version": 1}).encode("utf-8"),
        )
        self.assertEqual(st_rb_nf, 404)

    def test_ephemeral_localhost_http_server_smoke(self) -> None:
        server = create_http_server(self.pipeline, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cli_demo_and_bench_emit_valid_json(self) -> None:
        code_demo, out_demo = run_cli(["demo", "--sample-dir", str(SAMPLE_DIR)])
        self.assertEqual(code_demo, 0)
        demo_doc = json.loads(out_demo)
        self.assertEqual(demo_doc["mode"], "demo")
        self.assertEqual(demo_doc["committed_batches"], 2)

        code_bench, out_bench = run_cli(["bench", "--items", "300", "--batches", "6"])
        self.assertEqual(code_bench, 0)
        bench_doc = json.loads(out_bench)
        self.assertEqual(bench_doc["mode"], "bench")
        self.assertTrue(bench_doc["linear_memory_ok"])

    def test_cli_fault_replay_passes_all_drills(self) -> None:
        code, out = run_cli(["fault-replay"])
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertEqual(doc["mode"], "fault-replay")
        self.assertTrue(doc["all_passed"])
        self.assertTrue(doc["parity_probe"]["all_matched"])
        self.assertTrue(doc["rollback_isolation_drill"]["stale_blocked_fence"])
        self.assertTrue(doc["rollback_isolation_drill"]["stale_blocked_scheduler"])
        self.assertTrue(doc["rollback_isolation_drill"]["stale_blocked_ledger"])


if __name__ == "__main__":
    unittest.main()
