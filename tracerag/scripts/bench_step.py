"""Phase 6B step measurement: one script, same numbers for every optimization.

python scripts/bench_step.py
Prints: build_s, p50_ms, recall@10 (n=20k clustered, m=16, efc=200, ef=50).
"""

from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, ".")

from benchmarks.datasets import make_clustered, percentile, split_queries  # noqa: E402
from tracerag.index.brute import BruteForceIndex  # noqa: E402
from tracerag.index.hnsw import HNSWIndex  # noqa: E402


def main() -> None:
    vecs = make_clustered(20_000, 384, 50, 0.05, seed=42)
    iv, qv = split_queries(vecs, 200, 42)
    ids = list(range(len(iv)))

    t0 = time.perf_counter()
    idx = HNSWIndex(m=16, ef_construction=200, ef_search=50, seed=42)
    idx.add(ids, iv)
    build = time.perf_counter() - t0

    for q in qv[:10]:
        idx.search(q, 10)  # warmup
    lat = []
    for q in qv:
        t1 = time.perf_counter()
        idx.search(q, 10)
        lat.append((time.perf_counter() - t1) * 1000)

    brute = BruteForceIndex()
    brute.add(ids, iv)
    hits = sum(
        len({i for i, _ in idx.search(q, 10)} & {i for i, _ in brute.search(q, 10)}) for q in qv
    )
    recall = hits / (len(qv) * 10)
    print(
        f"build={build:.1f}s p50={percentile(lat, 50):.3f}ms "
        f"p95={percentile(lat, 95):.3f}ms recall@10={recall:.4f}"
    )


if __name__ == "__main__":
    main()
