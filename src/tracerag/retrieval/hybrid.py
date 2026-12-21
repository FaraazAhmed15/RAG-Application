"""Hybrid retrieval: RRF fusion of vector and BM25 rankings."""

from dataclasses import dataclass, field
from typing import Any, Protocol

from tracerag.index.topk import TopK


class _VectorIndex(Protocol):
    def search(self, q: Any, k: int) -> list[tuple[int, float]]: ...


class _KeywordIndex(Protocol):
    def search(self, query: str, k: int) -> list[tuple[int, float]]: ...


class _Embedder(Protocol):
    def embed(self, texts: list[str]) -> Any: ...


def rrf_fuse(
    rankings: list[list[tuple[int, float]]],
    rrf_k: int = 60,
    top_n: int = 10,
    weights: list[float] | None = None,
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum_i w_i / (rrf_k + rank_i(d))."""
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights length must match rankings length")
    fused: dict[int, float] = {}
    for w, ranking in zip(weights, rankings, strict=True):
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + w / (rrf_k + rank)
    tk = TopK(top_n)
    for doc_id, s in fused.items():
        tk.push(s, doc_id)
    return tk.results()


@dataclass
class HybridResult:
    ids: list[int]
    scores: list[float]
    vector_ranks: dict[int, int] = field(default_factory=dict)  # id -> 1-based rank
    bm25_ranks: dict[int, int] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)  # embed/vector/bm25/fuse ms
    # Phase 6E (sharded retrieval): a shard timed out / errored and its hits
    # are missing; the query still succeeded on the healthy shards.
    partial: bool = False
    failed_shards: list[str] = field(default_factory=list)


class HybridRetriever:
    def __init__(
        self,
        vector_index: _VectorIndex,
        keyword_index: _KeywordIndex,
        embedder: _Embedder,
        rrf_k: int = 60,
    ) -> None:
        self._vi = vector_index
        self._ki = keyword_index
        self._emb = embedder
        self._rrf_k = rrf_k

    def _ranks(self, ranking: list[tuple[int, float]]) -> dict[int, int]:
        return {doc_id: r for r, (doc_id, _s) in enumerate(ranking, start=1)}

    def search(self, query: str, k: int, mode: str = "hybrid") -> HybridResult:
        if mode not in {"hybrid", "vector", "bm25"}:
            raise ValueError(f"unknown mode: {mode!r}")
        if k <= 0:
            return HybridResult(ids=[], scores=[])

        import time

        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        vec_hits: list[tuple[int, float]] = []
        bm_hits: list[tuple[int, float]] = []
        if mode in {"hybrid", "vector"}:
            qv = self._emb.embed([query])[0]
            t1 = time.perf_counter()
            timings["embed"] = (t1 - t0) * 1000
            vec_hits = self._vi.search(qv, k)
            timings["vector"] = (time.perf_counter() - t1) * 1000
        if mode in {"hybrid", "bm25"}:
            t2 = time.perf_counter()
            bm_hits = self._ki.search(query, k)
            timings["bm25"] = (time.perf_counter() - t2) * 1000
        timings["fuse"] = (time.perf_counter() - t0) * 1000

        if mode == "vector":
            return HybridResult(
                ids=[i for i, _s in vec_hits],
                scores=[s for _i, s in vec_hits],
                vector_ranks=self._ranks(vec_hits),
                timings=timings,
            )
        if mode == "bm25":
            return HybridResult(
                ids=[i for i, _s in bm_hits],
                scores=[s for _i, s in bm_hits],
                bm25_ranks=self._ranks(bm_hits),
                timings=timings,
            )
        fused = rrf_fuse([vec_hits, bm_hits], rrf_k=self._rrf_k, top_n=k)
        return HybridResult(
            ids=[i for i, _s in fused],
            scores=[s for _i, s in fused],
            vector_ranks=self._ranks(vec_hits),
            bm25_ranks=self._ranks(bm_hits),
            timings=timings,
        )
