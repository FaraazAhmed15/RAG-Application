"""ShardedRetriever + shard clients (Phase 6E). See docs/SHARDING.md.

- Same search() contract as HybridRetriever, so RAGPipeline works unchanged.
- Fan-out via ThreadPoolExecutor with one shared per-shard timeout; a shard
  that times out or errors is skipped: partial=True + failed shard ids, the
  query never fails whole, failures counted in tracerag_shard_failures_total.
- Global BM25 stats (N, avgdl, df of the query terms) are merged from all
  shards, cached per stats version, and passed into every shard's scoring so
  BM25 scores are on one scale across shards.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from tracerag.index.bm25 import GlobalStats, tokenize_query
from tracerag.index.topk import TopK
from tracerag.interfaces import Embedder
from tracerag.obs import metrics
from tracerag.retrieval.hybrid import HybridResult, rrf_fuse
from tracerag.shard.shard import ShardService

Hit = tuple[int, float]
StatsMsg = dict[str, Any]  # {"n": int, "avgdl": float, "df": {term: int}}


def merge_stats(stats: list[StatsMsg]) -> GlobalStats:
    """Merge per-shard stats into corpus-wide stats (n summed, avgdl
    length-weighted, df summed)."""
    n = sum(int(s["n"]) for s in stats)
    avgdl = sum(float(s["avgdl"]) * int(s["n"]) for s in stats) / n if n else 0.0
    df: dict[str, int] = {}
    for s in stats:
        for term, d in (s.get("df") or {}).items():
            df[term] = df.get(term, 0) + int(d)
    return GlobalStats(n=n, avgdl=avgdl, df=df)


def merge_hits(hits: list[list[Hit]], k: int) -> list[Hit]:
    """Global top-k across shards by score (ties by id, same TopK rules)."""
    tk = TopK(k)
    for ranking in hits:
        for doc_id, score in ranking:
            tk.push(score, doc_id)
    return tk.results()


class ShardClient(Protocol):
    """Transport to one shard. DirectShardClient (in-process, tests) or
    HTTPShardClient (stdlib urllib; no new dependency)."""

    shard_id: str

    def search(
        self,
        query_vec: NDArray[np.float32] | None,
        query_text: str,
        k: int,
        global_stats: GlobalStats | None = None,
    ) -> tuple[list[Hit], list[Hit]]: ...

    def stats(self, query_terms: list[str]) -> StatsMsg: ...


class DirectShardClient:
    """In-process client: calls a local ShardService directly."""

    def __init__(self, shard_id: str, service: ShardService) -> None:
        self.shard_id = shard_id
        self._svc = service

    def search(
        self,
        query_vec: NDArray[np.float32] | None,
        query_text: str,
        k: int,
        global_stats: GlobalStats | None = None,
    ) -> tuple[list[Hit], list[Hit]]:
        return self._svc.search(query_vec, query_text, k, global_stats=global_stats)

    def stats(self, query_terms: list[str]) -> StatsMsg:
        return self._svc.stats(query_terms)


class HTTPShardClient:
    """HTTP client for one shard server (tracerag.shard.server), stdlib only.

    Payloads are small (k <= a few hundred floats of query vector + hit lists);
    keep-alive is left to urllib's default per-request connection.
    """

    def __init__(self, shard_id: str, base_url: str, internal_key: str, timeout_s: float = 2.0):
        self.shard_id = shard_id
        self._base = base_url.rstrip("/")
        self._key = internal_key
        self._timeout_s = timeout_s

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        import urllib.request

        req = urllib.request.Request(
            f"{self._base}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "X-Internal-Key": self._key},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:  # noqa: S310
            out: dict[str, Any] = json.loads(resp.read().decode())
            return out

    def search(
        self,
        query_vec: NDArray[np.float32] | None,
        query_text: str,
        k: int,
        global_stats: GlobalStats | None = None,
    ) -> tuple[list[Hit], list[Hit]]:
        out = self._post(
            "/internal/search",
            {
                "query_vec": None if query_vec is None else [float(x) for x in query_vec],
                "query_text": query_text,
                "k": k,
                "global_stats": None
                if global_stats is None
                else {
                    "n": global_stats.n,
                    "avgdl": global_stats.avgdl,
                    "df": global_stats.df,
                },
            },
        )
        vec = [(int(i), float(s)) for i, s in out["vector_hits"]]
        bm = [(int(i), float(s)) for i, s in out["bm25_hits"]]
        return vec, bm

    def stats(self, query_terms: list[str]) -> StatsMsg:
        out: StatsMsg = self._post("/internal/stats", {"terms": query_terms})
        return out


class ShardedRetriever:
    """HybridRetriever-compatible retriever backed by N shards."""

    def __init__(
        self,
        clients: Sequence[ShardClient],
        embedder: Embedder,
        rrf_k: int = 60,
        timeout_s: float = 2.0,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        self._clients = list(clients)
        self._emb = embedder
        self._rrf_k = rrf_k
        self._timeout_s = timeout_s
        self._pool = executor or ThreadPoolExecutor(
            max_workers=max(1, len(self._clients)), thread_name_prefix="shard"
        )
        self._stats_version = 0  # bump via invalidate() after shard rebuilds
        self._stats_cache: dict[int, dict[str, Any]] = {}

    def invalidate(self) -> None:
        """Drop cached global stats (call after shards are re-inged/rebuilt)."""
        self._stats_version += 1
        self._stats_cache.clear()

    def _fan_out(self, fn: Any) -> tuple[dict[str, Any], list[str]]:
        """Run fn on every shard in parallel under one shared deadline.

        Returns (shard_id -> result, failed shard ids). Timed-out worker
        threads keep running to completion in the background (threads cannot
        be force-cancelled); their results are simply discarded.
        """
        futures: dict[str, Future[Any]] = {
            c.shard_id: self._pool.submit(fn, c) for c in self._clients
        }
        deadline = time.monotonic() + self._timeout_s
        out: dict[str, Any] = {}
        failed: list[str] = []
        for shard_id, fut in futures.items():
            try:
                out[shard_id] = fut.result(timeout=max(0.001, deadline - time.monotonic()))
            except Exception:  # noqa: BLE001 (timeout or shard/transport error)
                failed.append(shard_id)
                metrics.record_shard_failure(shard_id)
        return out, failed

    def _global_stats(self, terms: list[str]) -> GlobalStats | None:
        """Merged corpus stats for these terms, cached per stats version.

        A failed stats fan-out degrades to the responding shards' stats only
        (documented approximation); if NO shard answers, None is returned and
        shards fall back to local BM25 scoring.
        """
        if not self._clients:
            return None
        cache: dict[str, Any] = self._stats_cache.setdefault(self._stats_version, {})
        if "n" not in cache or any(t not in cache.get("df", {}) for t in terms):
            out, _failed = self._fan_out(lambda c: c.stats(terms))
            if not out:
                return None
            merged = merge_stats(list(out.values()))
            cache["n"] = merged.n
            cache["avgdl"] = merged.avgdl
            cache.setdefault("df", {}).update(merged.df)
        return GlobalStats(
            n=int(cache["n"]),
            avgdl=float(cache["avgdl"]),
            df={t: int(cache["df"].get(t, 0)) for t in terms},
        )

    @staticmethod
    def _ranks(ranking: list[Hit]) -> dict[int, int]:
        return {doc_id: r for r, (doc_id, _s) in enumerate(ranking, start=1)}

    def search(self, query: str, k: int, mode: str = "hybrid") -> HybridResult:
        if mode not in {"hybrid", "vector", "bm25"}:
            raise ValueError(f"unknown mode: {mode!r}")
        if k <= 0:
            return HybridResult(ids=[], scores=[])
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        qv: NDArray[np.float32] | None = None
        if mode in {"hybrid", "vector"}:
            qv = self._emb.embed([query])[0]
        timings["embed"] = (time.perf_counter() - t0) * 1000

        gs: GlobalStats | None = None
        t1 = time.perf_counter()
        if mode in {"hybrid", "bm25"}:
            gs = self._global_stats(tokenize_query(query))
        timings["bm25"] = (time.perf_counter() - t1) * 1000  # stats round(s)

        t2 = time.perf_counter()

        def _search(c: ShardClient) -> tuple[list[Hit], list[Hit]]:
            return c.search(qv, query, k, global_stats=gs)

        out, failed = self._fan_out(_search)
        timings["vector"] = (time.perf_counter() - t2) * 1000  # fan-out + merge
        vec_merged = merge_hits([v for v, _b in out.values()], k)
        bm_merged = merge_hits([b for _v, b in out.values()], k)
        timings["fuse"] = (time.perf_counter() - t0) * 1000

        if mode == "vector":
            return HybridResult(
                ids=[i for i, _s in vec_merged],
                scores=[s for _i, s in vec_merged],
                vector_ranks=self._ranks(vec_merged),
                timings=timings,
                partial=bool(failed),
                failed_shards=sorted(failed),
            )
        if mode == "bm25":
            return HybridResult(
                ids=[i for i, _s in bm_merged],
                scores=[s for _i, s in bm_merged],
                bm25_ranks=self._ranks(bm_merged),
                timings=timings,
                partial=bool(failed),
                failed_shards=sorted(failed),
            )
        fused = rrf_fuse([vec_merged, bm_merged], rrf_k=self._rrf_k, top_n=k)
        return HybridResult(
            ids=[i for i, _s in fused],
            scores=[s for _i, s in fused],
            vector_ranks=self._ranks(vec_merged),
            bm25_ranks=self._ranks(bm_merged),
            timings=timings,
            partial=bool(failed),
            failed_shards=sorted(failed),
        )
