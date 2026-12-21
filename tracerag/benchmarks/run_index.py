"""Index benchmark runner (Phase 6A).

CLI:
  python -m benchmarks.run_index --dataset synthetic --n 100000 --dim 384 \
      --indexes brute,hnsw,faiss_flat,faiss_hnsw --M 16 --efc 200 \
      --ef 10,20,50,100,200 --k 10 --queries 1000 --runs 3 --max-build-minutes 120

faiss is imported ONLY inside this module (bench extra), never in src/.
Fairness: faiss runs single-threaded (faiss.omp_set_num_threads(1)) so latency and
build time are comparable with our pure-Python indexes; note faiss's default
multi-threaded build would be faster - report it separately if needed.
RSS via psutil (dev extra, logged in
docs/DECISIONS.md): peak process RSS during build and steady RSS after build.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import platform
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from benchmarks.datasets import (
    exact_ground_truth,
    load_bvecs,
    load_fvecs,
    load_npy,
    make_clustered,
    percentile,
    split_queries,
)

try:  # optional at import time; only needed when faiss indexes are selected
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]


class SearchableIndex(Protocol):
    def add(self, ids: Any, vecs: Any) -> None: ...
    def search(self, q: np.ndarray, k: int) -> list[tuple[int, float]]: ...
    def save(self, path: str) -> None: ...


FAISS_IMPORT_ERROR = "faiss is not installed; install the bench extra (pip install .[bench])"


def _faiss() -> Any:
    try:
        import faiss  # local import: benchmarks-only, never a src/ dependency
    except ImportError as e:
        raise SystemExit(FAISS_IMPORT_ERROR) from e
    return faiss


class FaissFlat:
    """faiss IndexFlatIP wrapped in the add/search/save shape of our indexes.

    add() is called once per insert BLOCK (see _insert_with_progress), so the
    faiss index is created on the first call and extended afterwards.
    """

    def __init__(self) -> None:
        f = _faiss()
        f.omp_set_num_threads(1)
        self._f = f
        self._index = None  # type: ignore[assignment]
        self._ids: list[int] = []

    def add(self, ids: Any, vecs: Any) -> None:
        v = np.ascontiguousarray(vecs, dtype=np.float32)
        self._ids.extend(int(i) for i in ids)
        if self._index is None:
            self._index = self._f.IndexFlatIP(v.shape[1])
        self._index.add(v)

    def search(self, q: np.ndarray, k: int) -> list[tuple[int, float]]:
        d, i = self._index.search(np.asarray(q, dtype=np.float32).reshape(1, -1), k)
        return [(self._ids[int(pos)], float(s)) for s, pos in zip(d[0], i[0], strict=True)]

    def save(self, path: str) -> None:
        self._f.write_index(self._index, f"{path}.faissbin")


class FaissHNSW:
    """faiss IndexHNSWFlat with the same M / efConstruction as our HNSW run.

    add() is called once per insert BLOCK, so the faiss index is created on
    the first call and extended afterwards.
    """

    def __init__(self, m: int, ef_construction: int, ef_search: int) -> None:
        f = _faiss()
        f.omp_set_num_threads(1)
        self._f = f
        self._m, self._efc, self._efs = m, ef_construction, ef_search
        self._index = None  # type: ignore[assignment]
        self._ids: list[int] = []

    def add(self, ids: Any, vecs: Any) -> None:
        v = np.ascontiguousarray(vecs, dtype=np.float32)
        self._ids.extend(int(i) for i in ids)
        if self._index is None:
            self._index = self._f.IndexHNSWFlat(v.shape[1], self._m)
            self._index.hnsw.efConstruction = self._efc
            self._index.hnsw.efSearch = self._efs
        self._index.add(v)

    def search(self, q: np.ndarray, k: int) -> list[tuple[int, float]]:
        d, i = self._index.search(np.asarray(q, dtype=np.float32).reshape(1, -1), k)
        return [(self._ids[int(pos)], float(s)) for s, pos in zip(d[0], i[0], strict=True)]

    def save(self, path: str) -> None:
        self._f.write_index(self._index, f"{path}.faissbin")


# -- measurement helpers ------------------------------------------------------


def median_minmax(values: list[float]) -> tuple[float, float, float]:
    """Median plus min/max across runs (median of one value is itself)."""
    xs = sorted(values)
    mid = len(xs) // 2
    med = xs[mid] if len(xs) % 2 else 0.5 * (xs[mid - 1] + xs[mid])
    return float(med), float(xs[0]), float(xs[-1])


def _rss_mb() -> float:
    if psutil is not None:
        return psutil.Process().memory_info().rss / (1024 * 1024)
    return float("nan")  # dev extra not installed


class _Deadline:
    def __init__(self, seconds: float) -> None:
        self.t0 = time.perf_counter()
        self.seconds = seconds

    def expired(self) -> bool:
        return (time.perf_counter() - self.t0) > self.seconds

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0


def _insert_with_progress(
    index: SearchableIndex, ids: np.ndarray, vecs: np.ndarray, deadline: _Deadline
) -> tuple[bool, int, float, float]:
    """Add vectors in blocks with progress/ETA logging; honor the deadline.

    Returns (finished, n_inserted, elapsed_s, peak_rss_mb). Stops cleanly when
    the budget is exhausted, reporting exactly how many vectors went in.
    """
    block = max(1, min(4096, len(ids) // 10))
    peak = _rss_mb()
    last_log = 0.0
    for start in range(0, len(ids), block):
        if deadline.expired():
            return False, start, deadline.elapsed(), peak
        stop = min(start + block, len(ids))
        index.add(ids[start:stop], vecs[start:stop])
        peak = max(peak, _rss_mb())
        if deadline.expired():  # also stop cleanly after a slow block
            return False, stop, deadline.elapsed(), peak
        done = stop / len(ids)
        if time.perf_counter() - last_log > 5.0 and stop < len(ids):
            rate = stop / max(deadline.elapsed(), 1e-9)
            eta = (len(ids) - stop) / rate if rate > 0 else float("inf")
            print(
                f"  insert {stop}/{len(ids)} ({done:.0%}) "
                f"elapsed={deadline.elapsed():.1f}s eta={eta:.1f}s rss={peak:.0f}MB",
                file=sys.stderr,
            )
            last_log = time.perf_counter()
    return True, len(ids), deadline.elapsed(), peak


@dataclasses.dataclass
class BenchmarkResult:
    index: str
    status: str = "ok"  # ok | did_not_finish | error
    vectors_inserted: int = 0
    build_seconds: float = 0.0
    build_peak_rss_mb: float = 0.0
    steady_rss_mb: float = 0.0
    index_size_bytes: int = 0
    recall: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    latency_p99_ms: float | None = None
    qps: float | None = None
    build_seconds_minmax: tuple[float, float] | None = None
    recall_minmax: tuple[float, float] | None = None
    error: str | None = None


def bench_index(
    name: str,
    index: SearchableIndex,
    ids: np.ndarray,
    vecs: np.ndarray,
    queries: np.ndarray,
    gt: np.ndarray,
    k: int,
    efs: list[int],
    runs: int,
    build_deadline_s: float,
    cache_dir: str | None,
    out_dir: Path | None,
    index_factory: Callable[[], SearchableIndex] | None = None,
) -> BenchmarkResult:
    """Build, save, measure one index across `runs` repetitions.

    `efs` is used only by graph indexes via a set_ef hook; the generic path
    re-creates the index per ef with the factory in run_all.

    With runs > 1 a FRESH index is required per repetition: passing only
    `index` re-inserts into the same instance (duplicate ids / corrupted
    recall). `index_factory` (used by run_all) creates a new index per run;
    `index` alone keeps the single-run/test call shape.
    """
    del efs, cache_dir, out_dir  # ef sweep handled by run_all; kept for API symmetry
    res = BenchmarkResult(index=name)
    build_times: list[float] = []
    recalls: list[float] = []
    latencies: list[float] = []
    try:
        for _run in range(runs):
            index = index_factory() if index_factory is not None and _run > 0 else index
            deadline = _Deadline(build_deadline_s)
            finished, n_ins, build_s, peak = _insert_with_progress(index, ids, vecs, deadline)
            if not finished:
                res.status = "did_not_finish"
                res.vectors_inserted = n_ins
                res.build_seconds = build_s
                res.build_peak_rss_mb = peak
                res.error = f"exceeded max build time after inserting {n_ins} vectors"
                return res  # never hide a partial run: record and surface it
            build_times.append(build_s)
            res.vectors_inserted = n_ins
            res.build_peak_rss_mb = max(res.build_peak_rss_mb, peak)
            time.sleep(0.05)
            res.steady_rss_mb = max(res.steady_rss_mb, _rss_mb())

            # disk size after save()
            tmp = Path(f"bench_{name.replace('/', '_')}")
            index.save(str(tmp))
            res.index_size_bytes = max(
                res.index_size_bytes,
                sum(
                    p.stat().st_size
                    for suffix in (".faissbin", ".vecs.npy", ".ids.npy", ".meta.json")
                    for p in [Path(f"{tmp}{suffix}")]
                    if p.exists()
                ),
            )
            for p in Path(".").glob(f"{tmp}.*"):
                p.unlink()

            # recall@k vs exact ground truth
            hits = 0
            for qi in range(len(queries)):
                found = {i for i, _ in index.search(queries[qi], k)}
                hits += len(found & set(int(g) for g in gt[qi]))
            recalls.append(hits / (len(queries) * k))

            # single-thread latency: warmup then per-query perf_counter
            for qi in range(min(10, len(queries))):
                index.search(queries[qi], k)
            t0 = time.perf_counter()
            for qi in range(len(queries)):
                index.search(queries[qi], k)
                t1 = time.perf_counter()
                latencies.append((t1 - t0) * 1000)
                t0 = t1
    except Exception as e:  # noqa: BLE001 - record, never hide failures
        res.status = "error"
        res.error = f"{type(e).__name__}: {e}"
        return res

    res.status = "ok"
    res.build_seconds, res.build_seconds_minmax = (
        median_minmax(build_times)[0],
        (median_minmax(build_times)[1], median_minmax(build_times)[2]),
    )
    res.recall = median_minmax(recalls)[0]
    res.recall_minmax = (median_minmax(recalls)[1], median_minmax(recalls)[2])
    res.latency_p50_ms = percentile(latencies, 50)
    res.latency_p95_ms = percentile(latencies, 95)
    res.latency_p99_ms = percentile(latencies, 99)
    res.qps = 1000.0 / (sum(latencies) / len(latencies)) if latencies else 0.0
    return res


def run_all(
    factories: dict[str, Any],
    ids: np.ndarray,
    vecs: np.ndarray,
    queries: np.ndarray,
    gt: np.ndarray,
    k: int,
    efs: list[int],
    runs: int,
    build_deadline_s: float,
    n: int,
    out_dir: Path,
    cache_dir: str | None,
    params: dict[str, Any],
) -> list[BenchmarkResult]:
    """Benchmark every (index factory x ef) combination, write JSON + CSV."""
    results: list[BenchmarkResult] = []
    for name, factory in factories.items():
        for ef in efs:
            label = f"{name}@ef{ef}" if ef else name
            print(f"benchmarking {label} ...", file=sys.stderr)
            index = factory(params.get("M", 16), params.get("efc", 200), ef, params.get("seed", 42))
            fresh = lambda f=factory, e=ef: f(  # noqa: E731
                params.get("M", 16), params.get("efc", 200), e, params.get("seed", 42)
            )
            res = bench_index(
                name=label,
                index=index,
                ids=ids,
                vecs=vecs,
                queries=queries,
                gt=gt,
                k=k,
                efs=[ef],
                runs=runs,
                build_deadline_s=build_deadline_s,
                cache_dir=cache_dir,
                out_dir=out_dir,
                index_factory=fresh,
            )
            results.append(res)
            _write_json(out_dir, res, n, params, ef)
    _write_csv(out_dir, results, n)
    return results


def _environment() -> dict[str, Any]:
    env: dict[str, Any] = {
        "cpu_model": "",
        "cores": 0,
        "ram_gb": None,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "faiss": None,
        "git_commit": "",
    }
    if psutil is not None:
        env["cpu_model"] = platform.processor() or "unknown"
        env["cores"] = psutil.cpu_count(logical=True)
        env["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    try:
        import faiss  # type: ignore[import-not-found]

        env["faiss"] = getattr(faiss, "__version__", "unknown")
    except ImportError:
        pass
    try:
        import subprocess

        env["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
    except Exception:
        pass
    return env


def _write_json(
    out_dir: Path, res: BenchmarkResult, n: int, params: dict[str, Any], ef: int
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "index": res.index,
        "n": n,
        "status": res.status,
        "environment": _environment(),
        "parameters": {**params, "ef": ef, "k": params.get("k", 10)},
        "result": dataclasses.asdict(res),
    }
    (out_dir / f"{res.index.replace('@', '_')}_{n}.json".replace("/", "_")).write_text(
        json.dumps(payload, indent=2)
    )


CSV_FIELDS = [
    "index",
    "n",
    "status",
    "build_seconds",
    "build_seconds_min",
    "build_seconds_max",
    "build_peak_rss_mb",
    "steady_rss_mb",
    "index_size_bytes",
    "recall",
    "recall_min",
    "recall_max",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "qps",
    "vectors_inserted",
    "error",
]


def _write_csv(out_dir: Path, results: list[BenchmarkResult], n: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in results:
            bmn, bmx = r.build_seconds_minmax or (r.build_seconds, r.build_seconds)
            rmn, rmx = r.recall_minmax or (r.recall or 0.0, r.recall or 0.0)
            w.writerow(
                {
                    "index": r.index,
                    "n": n,
                    "status": r.status,
                    "build_seconds": f"{r.build_seconds:.3f}",
                    "build_seconds_min": f"{bmn:.3f}",
                    "build_seconds_max": f"{bmx:.3f}",
                    "build_peak_rss_mb": f"{r.build_peak_rss_mb:.1f}",
                    "steady_rss_mb": f"{r.steady_rss_mb:.1f}",
                    "index_size_bytes": r.index_size_bytes,
                    "recall": "" if r.recall is None else f"{r.recall:.4f}",
                    "recall_min": f"{rmn:.4f}",
                    "recall_max": f"{rmx:.4f}",
                    "latency_p50_ms": "" if r.latency_p50_ms is None else f"{r.latency_p50_ms:.3f}",
                    "latency_p95_ms": "" if r.latency_p95_ms is None else f"{r.latency_p95_ms:.3f}",
                    "latency_p99_ms": "" if r.latency_p99_ms is None else f"{r.latency_p99_ms:.3f}",
                    "qps": "" if r.qps is None else f"{r.qps:.1f}",
                    "vectors_inserted": r.vectors_inserted,
                    "error": r.error or "",
                }
            )


def _load_dataset(args: argparse.Namespace) -> np.ndarray:
    if args.dataset == "synthetic":
        return make_clustered(args.n, args.dim, args.clusters, args.cluster_std, args.seed)
    suffix = Path(args.dataset).suffix
    loader = {".npy": load_npy, ".fvecs": load_fvecs, ".bvecs": load_bvecs}.get(suffix)
    if loader is None:
        raise SystemExit(f"unsupported dataset {args.dataset!r} (synthetic|.npy|.fvecs|.bvecs)")
    return loader(args.dataset)


def _factories(args: argparse.Namespace) -> dict[str, Any]:
    from tracerag.index.brute import BruteForceIndex
    from tracerag.index.hnsw import HNSWIndex

    out: dict[str, Any] = {}
    for name in [n.strip() for n in args.indexes.split(",") if n.strip()]:
        if name == "brute":
            out["brute"] = lambda m, efc, ef, seed: BruteForceIndex()
        elif name == "hnsw":
            out["hnsw"] = lambda m, efc, ef, seed: HNSWIndex(
                m=m, ef_construction=efc, ef_search=ef, seed=seed
            )
        elif name == "faiss_flat":
            out["faiss_flat"] = lambda m, efc, ef, seed: FaissFlat()
        elif name == "faiss_hnsw":
            out["faiss_hnsw"] = lambda m, efc, ef, seed: FaissHNSW(m, efc, ef)
        else:
            raise SystemExit(f"unknown index {name!r} (brute|hnsw|faiss_flat|faiss_hnsw)")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="TraceRAG index benchmark harness")
    p.add_argument("--dataset", default="synthetic", help="synthetic or path to .npy/.fvecs/.bvecs")
    p.add_argument("--n", type=int, default=100_000)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--clusters", type=int, default=50)
    p.add_argument("--cluster-std", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--indexes", default="brute,hnsw")
    p.add_argument("--M", type=int, default=16)
    p.add_argument("--efc", type=int, default=200)
    p.add_argument("--ef", default="10,20,50,100,200")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--queries", type=int, default=1000)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--max-build-minutes", type=float, default=120)
    p.add_argument("--out", default="reports/index_bench")
    p.add_argument("--gt-cache", default="bench_cache/gt")
    args = p.parse_args(argv)

    vecs = _load_dataset(args)
    index_vecs, queries = split_queries(vecs, args.queries, args.seed)
    ids = np.arange(len(index_vecs), dtype=np.int64)
    gt = exact_ground_truth(index_vecs, queries, args.k, args.gt_cache)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out) / stamp
    efs = [int(e) for e in args.ef.split(",")] if args.indexes else []
    run_all(
        factories=_factories(args),
        ids=ids,
        vecs=index_vecs,
        queries=queries,
        gt=gt,
        k=args.k,
        efs=efs,
        runs=args.runs,
        build_deadline_s=args.max_build_minutes * 60,
        n=args.n,
        out_dir=out_dir,
        cache_dir=args.gt_cache,
        params={
            "M": args.M,
            "efc": args.efc,
            "seed": args.seed,
            "k": args.k,
            "cluster_std": args.cluster_std,
            "clusters": args.clusters,
        },
    )
    print(f"results written to {out_dir}/summary.csv", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
