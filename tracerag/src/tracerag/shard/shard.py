"""ShardService: one shard = its own vector index + BM25 index slice (Phase 6E).

Partitioning is by document (see docs/SHARDING.md): hash(doc_id) % n_shards,
so every chunk of a document lives on the same shard.
"""

import hashlib

import numpy as np
from numpy.typing import NDArray

from tracerag.index.bm25 import BM25Index, GlobalStats
from tracerag.interfaces import VectorIndex


def doc_shard(doc_id: str, n_shards: int) -> int:
    """Stable doc -> shard routing: hash(doc_id) % n_shards."""
    if n_shards <= 0:
        raise ValueError("n_shards must be positive")
    return int(hashlib.sha256(doc_id.encode()).hexdigest()[:15], 16) % n_shards


def chunk_vid(chunk_id: str) -> int:
    """Stable chunk_id -> int vector id (same contract as api.jobs._vid)."""
    return int(hashlib.sha256(chunk_id.encode()).hexdigest()[:15], 16)


class ShardService:
    """Serves one shard's indexes. Routed queries pass global BM25 stats so
    scores are comparable across shards; without them, scoring is local to this
    shard (only valid for single-shard deployments)."""

    def __init__(self, vector_index: VectorIndex, keyword_index: BM25Index) -> None:
        self._vi = vector_index
        self._ki = keyword_index

    def search(
        self,
        query_vec: NDArray[np.float32] | None,
        query_text: str,
        k: int,
        global_stats: GlobalStats | None = None,
    ) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
        """Returns (vector_hits, bm25_hits), each (id, score) descending.

        query_vec may be None (BM25-only queries): the vector index is then
        skipped instead of erroring, so a mode="bm25" fan-out still answers."""
        vec_hits = self._vi.search(query_vec, k) if query_vec is not None else []
        bm_hits = self._ki.search(query_text, k, global_stats=global_stats)
        return vec_hits, bm_hits

    def stats(self, query_terms: list[str]) -> dict[str, object]:
        """Local collection stats: n, avgdl, df per requested term."""
        return self._ki.collection_stats(query_terms)
