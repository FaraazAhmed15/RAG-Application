"""ShardedRetriever tests: exactness, failure handling, stability, HNSW recall."""

from __future__ import annotations

import time

import pytest

from tracerag.index.bm25 import BM25Index
from tracerag.index.brute import BruteForceIndex
from tracerag.index.embedder import FakeEmbedder
from tracerag.index.hnsw import HNSWIndex
from tracerag.obs import metrics
from tracerag.retrieval.hybrid import HybridRetriever
from tracerag.shard.router import (
    DirectShardClient,
    ShardedRetriever,
    merge_hits,
    merge_stats,
)
from tracerag.shard.shard import ShardService, chunk_vid, doc_shard
from tracerag.types import Chunk

DIM = 24


def make_chunks(n_docs: int, chunks_per: int = 2) -> list[Chunk]:
    chunks: list[Chunk] = []
    for d in range(n_docs):
        for c in range(chunks_per):
            chunks.append(
                Chunk(
                    id=f"doc{d}::c{c}",
                    doc_id=f"doc{d}",
                    text=f"topic{d} unique{d}{c} retrieval vector search content",
                    start=c * 40,
                    end=c * 40 + 40,
                    section="body",
                )
            )
    return chunks


class CountingClient(DirectShardClient):
    """In-process client that counts stats()/search() calls (cache checks)."""

    def __init__(self, shard_id: str, service: ShardService) -> None:
        super().__init__(shard_id, service)
        self.stats_calls = 0

    def stats(self, query_terms: list[str]) -> dict[str, object]:
        self.stats_calls += 1
        return super().stats(query_terms)


class SlowClient(DirectShardClient):
    """Search sleeps past the router timeout -> shard 'times out'."""

    def __init__(self, shard_id: str, service: ShardService, sleep_s: float) -> None:
        super().__init__(shard_id, service)
        self._sleep_s = sleep_s

    def search(self, *args: object, **kw: object) -> object:
        time.sleep(self._sleep_s)
        return super().search(*args, **kw)  # type: ignore[arg-type]


class ErrorClient(DirectShardClient):
    """Shard that errors outright."""

    def search(self, *args: object, **kw: object) -> object:
        raise RuntimeError("shard exploded")


def build_parts(
    chunks: list[Chunk], n_shards: int, vector_cls: type, **hnsw_kw: object
) -> tuple[list[DirectShardClient], HybridRetriever]:
    emb = FakeEmbedder(DIM)
    vecs = emb.embed([c.text for c in chunks])
    vids = [chunk_vid(c.id) for c in chunks]
    services: list[ShardService] = []
    for i in range(n_shards):
        vi = vector_cls(**hnsw_kw) if vector_cls is HNSWIndex else vector_cls()
        ki = BM25Index()
        rows = [j for j, c in enumerate(chunks) if doc_shard(c.doc_id, n_shards) == i]
        if rows:
            vi.add([vids[j] for j in rows], vecs[rows])
            ki.add([vids[j] for j in rows], [chunks[j].text for j in rows])
        services.append(ShardService(vi, ki))
    clients = [DirectShardClient(f"shard-{i}", s) for i, s in enumerate(services)]
    whole_vi = vector_cls(**hnsw_kw) if vector_cls is HNSWIndex else vector_cls()
    whole_vi.add(vids, vecs)
    whole_ki = BM25Index()
    whole_ki.add(vids, [c.text for c in chunks])
    return clients, HybridRetriever(whole_vi, whole_ki, emb)


def test_merge_stats_sums_n_avgdl_df() -> None:
    merged = merge_stats(
        [
            {"n": 10, "avgdl": 5.0, "df": {"a": 3, "b": 1}},
            {"n": 30, "avgdl": 15.0, "df": {"a": 2, "c": 4}},
        ]
    )
    assert merged.n == 40
    assert merged.avgdl == pytest.approx((10 * 5.0 + 30 * 15.0) / 40)
    assert merged.df == {"a": 5, "b": 1, "c": 4}


def test_merge_hits_global_topk_order() -> None:
    merged = merge_hits([[(1, 0.9), (2, 0.5)], [(3, 0.95), (4, 0.1)]], 3)
    assert merged == [(3, 0.95), (1, 0.9), (2, 0.5)]


def test_sharded_equals_unsharded_brute_exact() -> None:
    chunks = make_chunks(24)
    clients, whole = build_parts(chunks, 2, BruteForceIndex)
    router = ShardedRetriever(clients, FakeEmbedder(DIM), timeout_s=10)
    for mode in ("hybrid", "vector", "bm25"):
        sh = router.search("topic5 retrieval", 8, mode)
        un = whole.search("topic5 retrieval", 8, mode)
        assert sh.ids == un.ids, mode
        assert sh.scores == pytest.approx(un.scores, rel=1e-6), mode


def test_global_stats_make_sharded_bm25_equal() -> None:
    chunks = make_chunks(30)
    clients, whole = build_parts(chunks, 2, BruteForceIndex)
    router = ShardedRetriever(clients, FakeEmbedder(DIM), timeout_s=10)
    for q in ("topic7", "retrieval topic11 vector", "unique30"):
        sh = router.search(q, 6, "bm25")
        un = whole.search(q, 6, "bm25")
        assert sh.ids == un.ids
        assert sh.scores == pytest.approx(un.scores, rel=1e-6)


def test_hnsw_sharded_recall_vs_unsharded() -> None:
    chunks = make_chunks(40, chunks_per=2)
    clients, _whole = build_parts(chunks, 2, HNSWIndex, m=8, ef_construction=60, ef_search=64)
    router = ShardedRetriever(clients, FakeEmbedder(DIM), timeout_s=10)
    ref = build_parts(chunks, 1, BruteForceIndex)[1]
    recalls = []
    for d in range(20):
        q = f"topic{d} retrieval"
        sh = router.search(q, 10, "vector")
        ref_ids = ref.search(q, 10, "vector").ids
        recalls.append(len(set(sh.ids) & set(ref_ids)) / 10.0)
    assert sum(recalls) / len(recalls) >= 0.95


def test_timeout_yields_partial_with_healthy_results() -> None:
    chunks = make_chunks(24)
    clients, _ = build_parts(chunks, 2, BruteForceIndex)
    slow = SlowClient("shard-slow", clients[1]._svc, sleep_s=1.0)
    router = ShardedRetriever([clients[0], slow], FakeEmbedder(DIM), timeout_s=0.05)
    res = router.search("topic3 retrieval", 8)
    assert res.partial is True
    assert res.failed_shards == ["shard-slow"]
    # equals what the single healthy shard would return alone
    alone = ShardedRetriever(
        [DirectShardClient("shard-0", clients[0]._svc)], FakeEmbedder(DIM), timeout_s=10
    )
    assert res.ids == alone.search("topic3 retrieval", 8).ids
    assert res.scores == pytest.approx(alone.search("topic3 retrieval", 8).scores, rel=1e-6)


def test_erroring_shard_counted_in_metrics() -> None:
    chunks = make_chunks(12)
    clients, _ = build_parts(chunks, 2, BruteForceIndex)
    bad = ErrorClient("shard-bad", clients[1]._svc)
    metrics.reset()
    router = ShardedRetriever([clients[0], bad], FakeEmbedder(DIM), timeout_s=2)
    res = router.search("topic2 retrieval", 5)
    assert res.partial is True and res.failed_shards == ["shard-bad"]
    assert "tracerag_shard_failures_total" in metrics.render()[0]


def test_stable_results_and_stats_cache() -> None:
    chunks = make_chunks(16)
    clients, _ = build_parts(chunks, 2, BruteForceIndex)
    counting = [CountingClient(f"shard-{i}", clients[i]._svc) for i in range(2)]
    router = ShardedRetriever(counting, FakeEmbedder(DIM), timeout_s=10)
    q = "topic9 retrieval"
    r1 = router.search(q, 8)
    r2 = router.search(q, 8)
    assert r1.ids == r2.ids and r1.scores == pytest.approx(r2.scores, rel=1e-6)
    assert sum(c.stats_calls for c in counting) == 2  # one round on first query
    router.invalidate()
    router.search(q, 8)
    assert sum(c.stats_calls for c in counting) == 4  # version bump -> refetch


def test_all_shards_fail_returns_partial_empty() -> None:
    chunks = make_chunks(6)
    clients, _ = build_parts(chunks, 2, BruteForceIndex)
    bad = [ErrorClient("a", clients[0]._svc), ErrorClient("b", clients[1]._svc)]
    router = ShardedRetriever(bad, FakeEmbedder(DIM), timeout_s=1)
    res = router.search("topic1 retrieval", 5)
    assert res.ids == [] and res.partial is True
    assert res.failed_shards == ["a", "b"]
