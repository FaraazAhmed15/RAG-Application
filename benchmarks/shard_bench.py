"""1-shard vs 2-shard benchmark on the same data (Phase 6E).

For every configuration (n_shards in {1, 2}) with BruteForce shards:
- recall@10 of the sharded router vs the unsharded single index,
- p50/p95 search latency (router wall time, in-process clients),
- memory per shard: RSS delta while building each shard's indexes (psutil).

Run:  python -m benchmarks.shard_bench --n 500 --chunks-per 2 --queries 100
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import psutil

from tracerag.index.bm25 import BM25Index
from tracerag.index.brute import BruteForceIndex
from tracerag.index.embedder import FakeEmbedder
from tracerag.retrieval.hybrid import HybridRetriever
from tracerag.shard.router import DirectShardClient, ShardedRetriever
from tracerag.shard.shard import ShardService, chunk_vid, doc_shard
from tracerag.types import Chunk

DIM = 32


def make_chunks(n_docs: int, chunks_per: int) -> list[Chunk]:
    return [
        Chunk(
            id=f"doc{d}::c{c}",
            doc_id=f"doc{d}",
            text=f"topic{d} unique{d}{c} retrieval vector search benchmark filler",
            start=c * 40,
            end=c * 40 + 40,
            section="body",
        )
        for d in range(n_docs)
        for c in range(chunks_per)
    ]


def build_sharded(
    chunks: list[Chunk], n_shards: int, emb: FakeEmbedder
) -> tuple[ShardedRetriever, list[ShardService]]:
    vecs = emb.embed([c.text for c in chunks])
    vids = [chunk_vid(c.id) for c in chunks]
    services: list[ShardService] = []
    for i in range(n_shards):
        vi, ki = BruteForceIndex(), BM25Index()
        rows = [j for j, c in enumerate(chunks) if doc_shard(c.doc_id, n_shards) == i]
        if rows:
            vi.add([vids[j] for j in rows], vecs[rows])
            ki.add([vids[j] for j in rows], [chunks[j].text for j in rows])
        services.append(ShardService(vi, ki))
    clients = [DirectShardClient(f"shard-{i}", s) for i, s in enumerate(services)]
    return ShardedRetriever(clients, emb, timeout_s=30.0), services


def rss_delta_mb() -> float:
    """Current process RSS (MB); read before/after shard builds."""
    proc = psutil.Process()
    return proc.memory_info().rss / (1024 * 1024)


def bench(n_docs: int, chunks_per: int, n_queries: int, k: int, out_csv: str | None) -> None:
    emb = FakeEmbedder(DIM)
    chunks = make_chunks(n_docs, chunks_per)
    queries = [f"topic{d} retrieval" for d in range(n_queries)]
    rows: list[dict[str, object]] = []

    # unsharded reference
    vi, ki = BruteForceIndex(), BM25Index()
    vecs = emb.embed([c.text for c in chunks])
    vids = [chunk_vid(c.id) for c in chunks]
    vi.add(vids, vecs)
    ki.add(vids, [c.text for c in chunks])
    whole = HybridRetriever(vi, ki, emb)

    for n_shards in (1, 2):
        rss_before = rss_delta_mb()
        t0 = time.perf_counter()
        router, services = build_sharded(chunks, n_shards, emb)
        build_s = time.perf_counter() - t0
        per_shard_mb = (rss_delta_mb() - rss_before) / max(1, n_shards)

        latencies: list[float] = []
        recalls: list[float] = []
        ref_latencies: list[float] = []
        for q in queries:
            t1 = time.perf_counter()
            sh = router.search(q, k, "hybrid")
            latencies.append((time.perf_counter() - t1) * 1000)
            t2 = time.perf_counter()
            ref = whole.search(q, k, "hybrid")
            ref_latencies.append((time.perf_counter() - t2) * 1000)
            recalls.append(len(set(sh.ids) & set(ref.ids)) / k)
        lat_sorted = sorted(latencies)
        p50 = lat_sorted[len(lat_sorted) // 2]
        p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))]
        ref_sorted = sorted(ref_latencies)
        unsharded_p50 = ref_sorted[len(ref_sorted) // 2]
        unsharded_p95 = ref_sorted[int(0.95 * (len(ref_sorted) - 1))]
        recall = sum(recalls) / len(recalls)
        print(
            f"n_shards={n_shards} docs={n_docs} chunks={len(chunks)}: "
            f"recall@{k}={recall:.4f} "
            f"p50={p50:.2f}ms p95={p95:.2f}ms "
            f"build={build_s:.2f}s per_shard_rss={per_shard_mb:.1f}MB "
            f"shard_chunks={[int(s.stats([])['n']) for s in services]}"
        )
        rows.append(
            {
                "n_shards": n_shards,
                "docs": n_docs,
                "chunks": len(chunks),
                "k": k,
                "recall": f"{recall:.4f}",
                "p50_ms": f"{p50:.3f}",
                "p95_ms": f"{p95:.3f}",
                "build_s": f"{build_s:.3f}",
                "per_shard_rss_mb": f"{per_shard_mb:.2f}",
                "unsharded_p50_ms": f"{unsharded_p50:.3f}",
                "unsharded_p95_ms": f"{unsharded_p95:.3f}",
            }
        )
    if out_csv:
        out = Path(out_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"results written to {out}")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="1 vs 2 shard benchmark")
    p.add_argument("--n", type=int, default=500, help="documents")
    p.add_argument("--chunks-per", type=int, default=2)
    p.add_argument("--queries", type=int, default=50)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--out", default="reports/shard_bench/shard.csv")
    args = p.parse_args(argv)
    np.random.seed(0)
    bench(args.n, args.chunks_per, args.queries, args.k, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
