"""Locust load test for TraceRAG POST /query. See docs/LOAD_TEST.md.

Environment (set by benchmarks/load/run_matrix.py, or by hand):
- TRACERAG_LOAD_API_KEY      X-API-Key value the load clients send
- TRACERAG_LOAD_RECORDS      path for the per-request records CSV (measured run)
- TRACERAG_LOAD_GOLDEN       golden.jsonl path (dev questions = query pool)
- TRACERAG_LOAD_CLASS        cold | warm (the other user class gets weight 0)
- TRACERAG_LOAD_THINK_MIN/MAX think-time range in seconds (default 1..5)
- TRACERAG_LOAD_WARM_POOL    WarmUser pool size (default 5)

ColdUser asks unique variants of golden dev questions (cache mostly misses);
WarmUser repeats a small pool verbatim (cache mostly hits). Every request row
is recorded with status and latency; 200-responses that abstain are counted
SEPARATELY from errors (shape failures are recorded as status 0).
"""

from __future__ import annotations

import csv
import itertools
import os
import threading
import time

from locust import HttpUser, between, events, task

from benchmarks.load.queries import find_golden, load_dev_questions, seed_offset, vary_question

API_KEY = os.environ.get("TRACERAG_LOAD_API_KEY", "")
RECORDS_PATH = os.environ.get("TRACERAG_LOAD_RECORDS", "")
GOLDEN_PATH = os.environ.get("TRACERAG_LOAD_GOLDEN") or find_golden()
THINK_MIN = float(os.environ.get("TRACERAG_LOAD_THINK_MIN", "1"))
THINK_MAX = float(os.environ.get("TRACERAG_LOAD_THINK_MAX", "5"))
WARM_POOL_SIZE = int(os.environ.get("TRACERAG_LOAD_WARM_POOL", "5"))

QUESTIONS = load_dev_questions(GOLDEN_PATH)

# Per-cell seed offset (Phase 6F fix): see benchmarks.load.queries.seed_offset.
_variant_seed = itertools.count(seed_offset(RECORDS_PATH))
_variant_lock = threading.Lock()
_records: list[list[object]] = []
_records_lock = threading.Lock()


def _next_seed() -> int:
    """Shared monotonic counter (unique variants + pool offsets per user)."""
    with _variant_lock:
        return next(_variant_seed)


def shape_problems(body: object) -> list[str]:
    """/query response contract check; returns list of problems (empty = ok)."""
    problems: list[str] = []
    if not isinstance(body, dict):
        return ["body is not a JSON object"]
    if not isinstance(body.get("query_id"), str):
        problems.append("query_id")
    if not isinstance(body.get("answer"), str):
        problems.append("answer")
    if not isinstance(body.get("abstained"), bool):
        problems.append("abstained")
    if not isinstance(body.get("citations"), list):
        problems.append("citations")
    return problems


@events.test_start.add_listener
def _pick_user_class(environment: object, **_kw: object) -> None:
    """Activate only the requested class (TRACERAG_LOAD_CLASS); other gets weight 0."""
    active = os.environ.get("TRACERAG_LOAD_CLASS", "cold").lower()
    for user_cls in (ColdUser, WarmUser):
        user_cls.weight = 1 if user_cls.__name__.lower().startswith(active) else 0


@events.test_stop.add_listener
def _flush_records(environment: object, **_kw: object) -> None:
    if RECORDS_PATH and _records:
        with open(RECORDS_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["ts", "user_class", "status", "latency_ms", "abstained"])
            with _records_lock:
                writer.writerows(_records)


class BaseQueryUser(HttpUser):
    abstract = True
    wait_time = between(THINK_MIN, THINK_MAX)

    def _ask(self, question: str, tag: str) -> None:
        started = time.perf_counter()
        status = 0  # 0 = client-side failure (non-JSON body, shape check, exception)
        abstained = False
        headers = {"X-API-Key": API_KEY} if API_KEY else {}
        try:
            with self.client.post(
                "/query", json={"question": question}, headers=headers, catch_response=True
            ) as resp:
                status = resp.status_code
                if status != 200:
                    resp.failure(f"status {status}")
                else:
                    try:
                        body = resp.json()
                    except ValueError:
                        resp.failure("non-JSON body")
                    else:
                        problems = shape_problems(body)
                        if problems:
                            resp.failure(f"bad response shape: missing {', '.join(problems)}")
                        else:
                            abstained = bool(body["abstained"])
                            resp.success()
        finally:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            with _records_lock:
                _records.append([f"{time.time():.3f}", tag, status, latency_ms, int(abstained)])


class ColdUser(BaseQueryUser):
    """Unique varied questions -> the answer cache mostly misses."""

    tag = "cold"

    @task
    def ask_unique(self) -> None:
        seed = _next_seed()
        base = QUESTIONS[seed % len(QUESTIONS)]
        self._ask(vary_question(base, seed), self.tag)


class WarmUser(BaseQueryUser):
    """Small repeated pool -> the answer cache mostly hits."""

    tag = "warm"

    def on_start(self) -> None:
        self._n = 0
        offset = _next_seed() % WARM_POOL_SIZE
        self._pool = [QUESTIONS[i % len(QUESTIONS)] for i in range(offset, offset + WARM_POOL_SIZE)]

    @task
    def ask_repeated(self) -> None:
        self._ask(self._pool[self._n % WARM_POOL_SIZE], self.tag)
        self._n += 1
