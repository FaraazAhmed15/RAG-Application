"""Pure analysis helpers for load-test results (unit-tested, no I/O side effects).

Inputs are CSV *texts* so tests feed synthetic data:
- per-request records (one row per /query call) -> per-cell summary metrics
- matrix rows (one per cell) -> saturation point per configuration

Saturation point: the first user count where p95 > 2x the single-user p95 OR
the error rate exceeds 1%.
"""

from __future__ import annotations

import csv
import io

from benchmarks.datasets import percentile

ERROR_RATE_THRESHOLD = 0.01  # 1%
P95_DEGRADE_FACTOR = 2.0  # p95 worse than 2x single-user p95

RECORD_COLUMNS = ("ts", "user_class", "status", "latency_ms", "abstained")
MATRIX_COLUMNS = (
    "user_class",
    "fake_llm_latency_ms",
    "workers",
    "users",
    "requests",
    "rps",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "error_rate",
    "abstain_rate",
    "cpu_mean",
    "cpu_max",
    "rss_max_mb",
)
# MATRIX_COLUMNS minus the string identifier column.
NUMERIC_COLUMNS = tuple(c for c in MATRIX_COLUMNS if c != "user_class")


def summarize_records(csv_text: str, duration_s: float) -> dict[str, float]:
    """Aggregate per-request records into cell metrics.

    A request counts as an error when status != 200 OR its shape check failed
    (the locustfile records shape failures as status 0). Abstentions are valid
    HTTP 200 answers without enough evidence: counted SEPARATELY from errors.
    """
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    missing = set(RECORD_COLUMNS) - set(rows[0].keys()) if rows else set()
    if not rows or missing:
        raise ValueError(f"records CSV missing columns: {sorted(missing or RECORD_COLUMNS)}")
    latencies: list[float] = []
    errors = 0
    abstentions = 0
    for row in rows:
        status = int(row["status"])
        latency = float(row["latency_ms"])
        latencies.append(latency)
        if status != 200:
            errors += 1
        elif row["abstained"].strip().lower() in ("1", "true"):
            abstentions += 1
    n = len(rows)
    requests = max(n, 1)
    return {
        "requests": float(n),
        "rps": n / duration_s if duration_s > 0 else 0.0,
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        "p99_ms": percentile(latencies, 99),
        "error_rate": errors / requests,
        "abstain_rate": abstentions / requests,
    }


def parse_matrix_csv(csv_text: str) -> list[dict[str, float]]:
    """Parse matrix.csv rows into dicts of the NUMERIC columns (user_class is
    an identifier, not a number, and is dropped)."""
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    missing = set(MATRIX_COLUMNS) - set(rows[0].keys()) if rows else set()
    if not rows or missing:
        raise ValueError(f"matrix CSV missing columns: {sorted(missing or MATRIX_COLUMNS)}")
    return [{k: float(row[k]) for k in NUMERIC_COLUMNS} for row in rows]


def find_saturation(rows: list[dict[str, float]]) -> dict[str, float | None]:
    """First user count where p95 degrades past 2x single-user p95 or errors > 1%.

    ``rows`` are matrix rows sharing (user_class, latency, workers), sorted by
    users ascending. Returns {"users", "reason"}; users is None when no
    saturation is observed within the tested range.
    """
    if not rows:
        raise ValueError("find_saturation: empty rows")
    ordered = sorted(rows, key=lambda r: r["users"])
    base = ordered[0]
    base_p95 = base["p95_ms"]
    if base_p95 <= 0:
        raise ValueError("find_saturation: single-user p95 must be positive")
    for row in ordered:
        if row["error_rate"] > ERROR_RATE_THRESHOLD:
            return {"users": row["users"], "reason": f"error_rate {row['error_rate']:.3f} > 1%"}
        if row["p95_ms"] > P95_DEGRADE_FACTOR * base_p95:
            return {
                "users": row["users"],
                "reason": f"p95 {row['p95_ms']:.1f} ms > 2x single-user {base_p95:.1f} ms",
            }
    return {"users": None, "reason": "not saturated within tested user counts"}
