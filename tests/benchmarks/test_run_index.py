"""Tests for run_index helpers (Phase 6A): did_not_finish, CSV/JSON artifacts.

Uses a FAKE slow index instead of real HNSW/faiss, so the test stays fast and
offline. run_index is driven through its public functions, not subprocess.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from benchmarks.run_index import (
    BenchmarkResult,
    bench_index,
    median_minmax,
    run_all,
)


class FakeIndex:
    """Searchable stand-in with a controllable build sleep."""

    def __init__(self, seconds: float, n_results: int = 3) -> None:
        self.seconds = seconds
        self.n_results = n_results

    def add(self, ids: Any, vecs: Any) -> None:
        if self.seconds > 0:
            time.sleep(self.seconds)

    def search(self, q: np.ndarray, k: int) -> list[tuple[int, float]]:
        return [(i, 1.0 - i / 100.0) for i in range(min(k, self.n_results))]

    def save(self, path: str) -> None:
        Path(f"{path}.fake").touch()


def _setup(n: int = 50, dim: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(n, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    queries = rng.normal(size=(5, dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    ids = np.arange(n, dtype=np.int64)
    gt = np.argsort(-(vecs @ queries.T).T, axis=1)[:, :3]
    return ids, vecs, queries, gt


def test_did_not_finish_recorded_with_elapsed_and_vectors() -> None:
    ids, vecs, queries, gt = _setup()
    slow = FakeIndex(seconds=1.5)
    t0 = time.perf_counter()
    res = bench_index(
        name="slow_fake",
        index=slow,
        ids=ids,
        vecs=vecs,
        queries=queries,
        gt=gt,
        k=3,
        efs=[8],
        runs=1,
        build_deadline_s=0.2,
        cache_dir=None,
        out_dir=None,
    )
    assert res.status == "did_not_finish"
    assert res.vectors_inserted < len(ids)
    assert res.build_seconds >= 0.1
    assert res.build_seconds <= time.perf_counter() - t0 + 1.0
    # never hide partial runs: results exist even on failure
    assert res.index == "slow_fake"


def test_bench_index_success_and_recall() -> None:
    ids, vecs, queries, gt = _setup()
    # FakeIndex returns ids 0..k-1; ground truth differs, recall < 1 but > 0
    res = bench_index(
        name="fast_fake",
        index=FakeIndex(0.0),
        ids=ids,
        vecs=vecs,
        queries=queries,
        gt=gt,
        k=3,
        efs=[4],
        runs=1,
        build_deadline_s=60,
        cache_dir=None,
        out_dir=None,
    )
    assert res.status == "ok"
    assert 0.0 <= res.recall <= 1.0
    assert res.latency_p50_ms > 0
    assert res.latency_p95_ms >= res.latency_p50_ms
    assert res.latency_p99_ms >= res.latency_p95_ms
    assert res.qps > 0
    assert res.index_size_bytes >= 0
    assert res.build_seconds >= 0


def test_median_minmax() -> None:
    vals = [3.0, 1.0, 5.0, 7.0, 9.0]
    med, lo, hi = median_minmax(vals)
    assert med == pytest.approx(5.0)
    assert (lo, hi) == (1.0, 9.0)


def test_run_all_writes_json_and_csv(tmp_path: object) -> None:
    ids, vecs, queries, gt = _setup()
    out_dir = Path(str(tmp_path))

    def fast_factory(m: int, efc: int, efs: int, seed: int) -> FakeIndex:
        return FakeIndex(0.0)

    def slow_factory(m: int, efc: int, efs: int, seed: int) -> FakeIndex:
        return FakeIndex(2.0)

    results = run_all(
        factories={"fast": fast_factory, "slow": slow_factory},
        ids=ids,
        vecs=vecs,
        queries=queries,
        gt=gt,
        k=3,
        efs=[4],
        runs=1,
        build_deadline_s=0.1,
        n=len(ids),
        out_dir=out_dir,
        cache_dir=None,
        params={"M": 16, "efc": 200},
    )
    by_name = {r.index.split("@")[0]: r for r in results}
    assert by_name["fast"].status == "ok"
    assert by_name["slow"].status == "did_not_finish"

    jsons = sorted(out_dir.rglob("*.json"))
    assert len(jsons) >= 2
    data = json.loads(jsons[0].read_text())
    assert "environment" in data
    assert data["environment"]["python"]  # non-empty string

    csv = next(out_dir.rglob("*.csv"))
    text = csv.read_text()
    assert "fast" in text and "slow" in text and "did_not_finish" in text


def test_benchmark_result_defaults() -> None:
    r = BenchmarkResult(index="x", status="did_not_finish")
    assert r.recall is None
    assert r.vectors_inserted == 0
    assert r.error is None


def test_bench_index_runs_gt_1_rebuilds_index_per_run() -> None:
    """runs>1 must rebuild a fresh index per repetition.

    Regression: re-inserting into the same instance duplicates ids (HNSW
    raises "duplicate id", faiss/brute corrupt recall). With index_factory,
    every run starts from an empty index.
    """
    ids, vecs, queries, gt = _setup()
    instances: list[SingleAddIndex] = []

    def factory() -> SingleAddIndex:
        idx = SingleAddIndex()
        instances.append(idx)
        return idx

    res = bench_index(
        name="single_add",
        index=factory(),  # first instance; runs>1 rebuild via index_factory
        ids=ids,
        vecs=vecs,
        queries=queries,
        gt=gt,
        k=3,
        efs=[4],
        runs=2,
        build_deadline_s=60,
        cache_dir=None,
        out_dir=None,
        index_factory=factory,
    )
    assert res.status == "ok"  # a second add into one instance would have raised
    assert len(instances) == 2  # one fresh index per run
    assert res.build_seconds_minmax is not None
    assert res.recall_minmax is not None


class SingleAddIndex(FakeIndex):
    """Fails loudly if the same id is inserted twice (cross-run reuse detector)."""

    def __init__(self) -> None:
        super().__init__(0.0)
        self.seen: set[int] = set()

    def add(self, ids: Any, vecs: Any) -> None:
        for i in ids:
            i = int(i)
            if i in self.seen:
                raise ValueError(f"duplicate id {i} re-inserted into the same instance")
            self.seen.add(i)
