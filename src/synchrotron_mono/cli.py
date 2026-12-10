"""Command-line interface for synchrotron_mono diagnostics, benchmarks, and server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from synchrotron_mono.http_api import create_http_server
from synchrotron_mono.pipeline import MonochromatorPipeline


def _default_sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser supporting demo, bench, fault-replay, and serve."""
    parser = argparse.ArgumentParser(
        prog="synchrotron_mono",
        description="Synchrotron monochromator thermal-drift invariant alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser(
        "demo",
        help="Run end-to-end sample crystal calibration and output JSON diagnostics",
    )
    demo_cmd.add_argument(
        "--sample-dir",
        type=Path,
        default=_default_sample_dir(),
        help="Directory containing sample crystal telemetry JSON fixtures",
    )
    demo_cmd.add_argument(
        "--db-path",
        type=str,
        default=":memory:",
        help="SQLite ledger path (defaults to :memory:)",
    )

    bench_cmd = sub.add_parser(
        "bench",
        help="Run throughput, p95 latency, and tracemalloc linear-memory probe",
    )
    bench_cmd.add_argument("--items", type=int, default=1600, help="Total telemetry frames")
    bench_cmd.add_argument("--batches", type=int, default=16, help="Number of microbatches")
    bench_cmd.add_argument(
        "--history-batches", type=int, default=0,
        help="Seed this many committed batches and probe commit latency vs history",
    )

    sub.add_parser(
        "fault-replay",
        help="Run 6-schedule parity suite plus stale-version, retraction, rollback, "
             "two-mirror protection, concurrency, and history-bound drills",
    )
    fuzz_cmd = sub.add_parser(
        "fuzz",
        help="Adversarial fault drill alias for fault-replay (two-mirror faults, scope, race)",
    )

    run_cmd = sub.add_parser(
        "run",
        help="Alias for demo: run end-to-end sample crystal calibration",
    )
    run_cmd.add_argument(
        "--sample-dir",
        type=Path,
        default=_default_sample_dir(),
        help="Directory containing sample crystal telemetry JSON fixtures",
    )
    run_cmd.add_argument("--db-path", type=str, default=":memory:", help="SQLite ledger path")

    serve_cmd = sub.add_parser(
        "serve",
        help="Start ThreadingHTTPServer REST API",
    )
    serve_cmd.add_argument("--host", type=str, default="0.0.0.0", help="Bind host")
    serve_cmd.add_argument("--port", type=int, default=8080, help="Bind port")
    serve_cmd.add_argument(
        "--db-path",
        type=str,
        default=os.environ.get("SYNCHROTRON_MONO_DB", ":memory:"),
        help="SQLite WAL database path",
    )

    return parser


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, str]:
    """Execute a CLI subcommand and return (exit_code, formatted_stdout)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command in ("demo", "run"):
        pipeline = MonochromatorPipeline(db_path=args.db_path)
        try:
            payload = pipeline.run_demo(sample_dir=args.sample_dir)
            return 0, json.dumps(payload, indent=2, sort_keys=True)
        finally:
            pipeline.close()

    if args.command == "bench":
        pipeline = MonochromatorPipeline(db_path=":memory:")
        try:
            result = pipeline.parity_suite.run_memory_benchmark(
                items=args.items,
                batches=args.batches,
            )
            payload = {"mode": "bench", **result.to_dict()}
            if getattr(args, "history_batches", 0) and args.history_batches > 0:
                mid = max(1, args.history_batches // 4)
                payload["history_scaling"] = pipeline.run_history_scaling_probe(
                    history_sizes=(0, mid, args.history_batches),
                    scan_frames=min(args.items, 512),
                )
            return 0, json.dumps(payload, indent=2, sort_keys=True)
        finally:
            pipeline.close()

    if args.command in ("fault-replay", "fuzz"):
        pipeline = MonochromatorPipeline(db_path=":memory:")
        try:
            payload = pipeline.run_fault_replay()
            exit_code = 0 if payload.get("all_passed") else 1
            return exit_code, json.dumps(payload, indent=2, sort_keys=True)
        finally:
            pipeline.close()

    if args.command == "serve":
        pipeline = MonochromatorPipeline(db_path=args.db_path)
        server = create_http_server(pipeline, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0, ""

    return 2, json.dumps({"error": f"unknown command: {args.command}"})


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint printing structured JSON output to stdout."""
    exit_code, output = run_cli(argv)
    if output:
        sys.stdout.write(output + "\n")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
