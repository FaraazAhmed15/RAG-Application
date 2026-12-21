"""Matrix load-test runner: launches the API server + locust per cell.

Matrix: users {1,5,10,25,50} x class {cold,warm} x fake_llm_latency_ms {0,800}
x uvicorn workers {1,2}. Each cell = 30 s warmup (discarded) + 180 s measured
run. Server CPU%/RSS are sampled with psutil over the uvicorn process tree
during the measured run. The server ALWAYS runs with the fake LLM
(use_fakes_for_llm_only) - never a paid API call.

Usage:
    python -m benchmarks.load.run_matrix --api-key <key> [--yes]
    (TRACERAG_API_KEYS / TRACERAG_INDEX_DIR / TRACERAG_DB_PATH env respected)

Outputs reports/load_matrix/<timestamp>/{matrix.csv, saturation.csv, server_*.log}.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

from benchmarks.load.analysis import MATRIX_COLUMNS, find_saturation, summarize_records
from benchmarks.load.server import (
    HEALTH_TIMEOUT_S,
    ServerSampler,
    start_server,
    stop_server,
    wait_health,
)

DEFAULT_USERS = (1, 5, 10, 25, 50)
DEFAULT_CLASSES = ("cold", "warm")
DEFAULT_LATENCIES = (0.0, 800.0)
DEFAULT_WORKERS = (1, 2)
WARMUP_S = 30
RUN_S = 180
SERVER_START_ESTIMATE_S = 60
LOCUSTFILE = Path(__file__).with_name("locustfile.py")


def run_locust(
    host: str,
    port: int,
    users: int,
    user_class: str,
    seconds: int,
    api_key: str,
    golden: str,
    records_path: str | None,
) -> None:
    env = dict(os.environ)
    env.update(
        {
            "TRACERAG_LOAD_API_KEY": api_key,
            "TRACERAG_LOAD_GOLDEN": golden,
            "TRACERAG_LOAD_CLASS": user_class,
            "TRACERAG_LOAD_RECORDS": records_path or "",
        }
    )
    cmd = [
        sys.executable,
        "-m",
        "locust",
        "-f",
        str(LOCUSTFILE),
        "--headless",
        "-u",
        str(users),
        "-r",
        str(max(1, min(users, 10))),
        "-t",
        f"{seconds}s",
        "--host",
        f"http://{host}:{port}",
        "--only-summary",
    ]
    result = subprocess.run(cmd, env=env, check=False)
    if result.returncode != 0:
        print(f"  locust exit={result.returncode} (continuing; errors are part of the measurement)")


def write_csv(path: Path, columns: list[str], rows: list[dict[str, object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.load.run_matrix")
    parser.add_argument("--api-key", default=os.environ.get("TRACERAG_API_KEYS", "").split(",")[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8901)
    parser.add_argument("--users", type=int, nargs="+", default=list(DEFAULT_USERS))
    parser.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES))
    parser.add_argument("--latencies", type=float, nargs="+", default=list(DEFAULT_LATENCIES))
    parser.add_argument("--workers", type=int, nargs="+", default=list(DEFAULT_WORKERS))
    parser.add_argument("--warmup", type=int, default=WARMUP_S)
    parser.add_argument("--duration", type=int, default=RUN_S)
    parser.add_argument("--out", default=None)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args(argv)

    if not args.api_key:
        print("error: --api-key or TRACERAG_API_KEYS is required", file=sys.stderr)
        return 2
    from benchmarks.load.queries import find_golden

    golden = find_golden()
    index_dir = os.environ.get("TRACERAG_INDEX_DIR", "data/index")
    if not Path(f"{index_dir}.manifest.json").is_file():
        print(f"error: no index bundle at {index_dir}.manifest.json; ingest first", file=sys.stderr)
        return 2

    out_dir = Path(args.out or f"reports/load_matrix/{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = len(args.users) * len(args.classes) * len(args.latencies) * len(args.workers)
    server_starts = len(args.latencies) * len(args.workers)
    per_cell = args.warmup + args.duration + 5
    total_min = (cells * per_cell + server_starts * SERVER_START_ESTIMATE_S) / 60
    print(
        f"matrix: {cells} cells = {len(args.users)} users x {len(args.classes)} classes "
        f"x {len(args.latencies)} latencies x {len(args.workers)} worker counts; "
        f"{args.warmup}s warmup + {args.duration}s run per cell, {server_starts} server starts"
    )
    print(f"estimated total run time: {total_min:.0f} minutes; results -> {out_dir}")
    if not args.yes:
        print("dry run only. Re-run with --yes to start.")
        return 0

    rows: list[dict[str, object]] = []
    for workers in args.workers:
        for latency in args.latencies:
            log_path = out_dir / f"server_w{workers}_lat{int(latency)}.log"
            proc = start_server(args.host, args.port, workers, latency, args.api_key, log_path)
            try:
                wait_health(f"http://{args.host}:{args.port}", HEALTH_TIMEOUT_S)
                print(f"server up (workers={workers}, fake_llm_latency_ms={latency})")
                sampler = ServerSampler(proc.pid)
                for user_class in args.classes:
                    for users in args.users:
                        print(f"  cell: class={user_class} users={users} ...", flush=True)
                        run_locust(  # warmup run: records discarded
                            args.host,
                            args.port,
                            users,
                            user_class,
                            args.warmup,
                            args.api_key,
                            golden,
                            None,
                        )
                        records_path = out_dir / f"records_{user_class}_u{users}.csv"
                        sampler.start()
                        run_locust(
                            args.host,
                            args.port,
                            users,
                            user_class,
                            args.duration,
                            args.api_key,
                            golden,
                            str(records_path),
                        )
                        res = sampler.stop()
                        try:
                            summary = summarize_records(records_path.read_text(), args.duration)
                        except (OSError, ValueError) as e:
                            print(f"    no usable records ({e}); skipping cell", file=sys.stderr)
                            continue
                        row: dict[str, object] = {
                            "user_class": user_class,
                            "fake_llm_latency_ms": latency,
                            "workers": workers,
                            "users": users,
                            **summary,
                            **res,
                        }
                        rows.append(row)
                        write_csv(out_dir / "matrix.csv", list(MATRIX_COLUMNS), rows)
            finally:
                stop_server(proc)

    sat_rows: list[dict[str, object]] = []
    for user_class in args.classes:
        for latency in args.latencies:
            for workers in args.workers:
                cfg = [
                    r
                    for r in rows
                    if r["user_class"] == user_class
                    and float(r["fake_llm_latency_ms"]) == latency
                    and int(r["workers"]) == workers
                ]
                cfg.sort(key=lambda r: int(r["users"]))
                sat = find_saturation([dict(r) for r in cfg])
                sat_rows.append(
                    {
                        "user_class": user_class,
                        "fake_llm_latency_ms": latency,
                        "workers": workers,
                        "users": sat["users"],
                        "reason": sat["reason"],
                    }
                )
    write_csv(
        out_dir / "saturation.csv",
        ["user_class", "fake_llm_latency_ms", "workers", "users", "reason"],
        sat_rows,
    )
    print("\nsaturation points (first users where p95 > 2x single-user p95 or errors > 1%):")
    for r in sat_rows:
        print(
            f"  {r['user_class']:5s} lat={r['fake_llm_latency_ms']:>5.0f}ms "
            f"workers={r['workers']}: users={r['users']} ({r['reason']})"
        )
    print(f"done: {out_dir}/matrix.csv, {out_dir}/saturation.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
