"""Background jobs (Phase 5B): durable job records, one worker thread, safe index swap.

- JobStore: SQLite `jobs` table; queued/running jobs found at startup are marked
  failed with "interrupted by restart" (jobs do not survive restarts as zombies).
- JobManager: single background worker consuming an in-memory queue, one job at
  a time; fn(job_id, progress_cb) -> result dict; exceptions mark the job failed.
- Safe swap: ingest jobs build vector+BM25 in a staging bundle, os.replace the
  live bundle files, then reference-swap app.state.pipeline under a lock. In-flight
  queries keep their captured pipeline (old index); new queries get the new one.
  A failed job never touches the live bundle.
"""

import hashlib
import json
import os
import queue
import sqlite3
import threading
import uuid
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

from tracerag.config import Settings
from tracerag.index.bm25 import BM25Index
from tracerag.index.cache import LRUCache
from tracerag.index.persist import IndexBundle
from tracerag.ingest.pipeline import ingest_path
from tracerag.ingest.store import Store
from tracerag.obs import metrics
from tracerag.pipeline import RAGPipeline
from tracerag.retrieval.hybrid import HybridRetriever
from tracerag.types import Chunk

ProgressFn = Callable[[float], None]
JobFn = Callable[[str, ProgressFn], dict[str, Any]]


def _load_vector_cls(name: str) -> Any:
    if name == "BruteForceIndex":
        from tracerag.index.brute import BruteForceIndex

        return BruteForceIndex
    from tracerag.index.hnsw import HNSWIndex

    return HNSWIndex


def _vid(chunk_id: str) -> int:
    return int(hashlib.sha256(chunk_id.encode()).hexdigest()[:15], 16)


class JobStore:
    def __init__(self, path: str):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS jobs ("
            " job_id TEXT PRIMARY KEY, type TEXT NOT NULL,"
            " status TEXT NOT NULL, created_at TEXT, started_at TEXT,"
            " finished_at TEXT, progress REAL, result_json TEXT, error TEXT)"
        )
        self.conn.commit()

    def _now(self) -> str:
        return datetime.now(UTC).isoformat()

    def create(self, job_id: str, job_type: str) -> None:
        self.conn.execute(
            "INSERT INTO jobs (job_id, type, status, created_at, progress)"
            " VALUES (?, ?, 'queued', ?, 0)",
            (job_id, job_type, self._now()),
        )
        self.conn.commit()

    def set_status(self, job_id: str, status: str) -> None:
        col = "started_at" if status == "running" else "finished_at"
        self.conn.execute(
            f"UPDATE jobs SET status=?, {col}=? WHERE job_id=?", (status, self._now(), job_id)
        )
        self.conn.commit()

    def set_progress(self, job_id: str, progress: float) -> None:
        self.conn.execute("UPDATE jobs SET progress=? WHERE job_id=?", (float(progress), job_id))
        self.conn.commit()

    def finish(self, job_id: str, status: str, result_json: str | None, error: str | None) -> None:
        self.conn.execute(
            "UPDATE jobs SET status=?, finished_at=?, progress=?, result_json=?, error=?"
            " WHERE job_id=?",
            (
                status,
                self._now(),
                1.0 if status == "succeeded" else None,
                result_json,
                error,
                job_id,
            ),
        )
        self.conn.commit()

    def get(self, job_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["result"] = json.loads(d.pop("result_json")) if d.get("result_json") else None
        return d

    def recover(self) -> int:
        """Mark queued/running jobs failed: they were interrupted by a restart."""
        cur = self.conn.execute(
            "UPDATE jobs SET status='failed', finished_at=?, error='interrupted by restart'"
            " WHERE status IN ('queued','running')",
            (self._now(),),
        )
        self.conn.commit()
        return int(cur.rowcount or 0)


class JobManager:
    """Single worker thread, one job at a time; fn(job_id, progress) -> result."""

    def __init__(self, store: JobStore):
        self.store = store
        self._q: queue.Queue[tuple[str, JobFn] | None] = queue.Queue()
        self._thread: threading.Thread | None = None

    def recover(self) -> int:
        return self.store.recover()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="tracerag-jobs", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._q.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5)

    def enqueue(self, job_type: str, fn: JobFn) -> str:
        job_id = uuid.uuid4().hex[:12]
        self.store.create(job_id, job_type)
        self._q.put((job_id, fn))
        return job_id

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            job_id, fn = item
            self.store.set_status(job_id, "running")
            try:

                def progress(p: float, _j: str = job_id) -> None:
                    self.store.set_progress(_j, p)

                result = fn(job_id, progress)
            except Exception as exc:  # job isolation: record, never crash the worker
                self.store.finish(job_id, "failed", None, f"{type(exc).__name__}: {exc}")
                _record_job_metric(self.store, job_id, "failed")
            else:
                self.store.finish(job_id, "succeeded", json.dumps(result), None)
                _record_job_metric(self.store, job_id, "succeeded")


def _record_job_metric(store: JobStore, job_id: str, status: str) -> None:
    row = store.get(job_id)
    if row is not None:
        metrics.record_job(str(row["type"]), status)


class _Components(Protocol):
    embedder: Any
    reranker: Any
    llm: Any


def assemble_pipeline(
    settings: Settings,
    bundle_base: str,
    store: Store,
    overrides: dict[str, Any],
    components: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Any, dict[str, Chunk], str]:
    """Load the bundle at bundle_base and build a pipeline.

    Returns (components, pipeline, chunk_by_id, index_version). With existing
    components (swap path) they are reused unchanged; otherwise built from
    settings.use_fakes / overrides. With settings.shards set (Phase 6E) the
    retriever is a ShardedRetriever over HTTP shard clients instead and the
    local bundle is not loaded.
    """
    if settings.shards:
        return _assemble_sharded(settings, store, overrides, components)
    with open(f"{bundle_base}.manifest.json") as f:
        manifest: dict[str, Any] = json.load(f)
    vector_cls = _load_vector_cls(str(manifest["vector_type"]))
    try:
        vi, ki, _m = IndexBundle.load(bundle_base, vector_cls, settings.embedding_model)
    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError(f"cannot start: index bundle at {bundle_base}: {exc}") from exc

    comps = dict(components or {})
    if "embedder" not in comps:
        comps["embedder"] = overrides.get("embedder") or _make_embedder(settings, vi)
    if "reranker" not in comps:
        comps["reranker"] = overrides.get("reranker") or _make_reranker(settings)
    if "llm" not in comps:
        comps["llm"] = overrides.get("llm") or _make_llm(settings)
    lookup: dict[int, Chunk] = {}
    by_id: dict[str, Chunk] = {}
    for c in store.iter_chunks():
        lookup[_vid(c.id)] = c
        by_id[c.id] = c
    retriever = HybridRetriever(
        vector_index=cast(Any, vi), keyword_index=cast(Any, ki), embedder=comps["embedder"]
    )
    pipeline = RAGPipeline(
        retriever=retriever,
        reranker=comps["reranker"],
        llm=comps["llm"],
        cache=LRUCache(capacity=settings.cache_size),
        settings=settings,
        chunk_lookup=lookup.get,
        index_version=str(manifest["index_version"]),
    )
    return comps, pipeline, by_id, str(manifest["index_version"])


def _assemble_sharded(
    settings: Settings,
    store: Store,
    overrides: dict[str, Any],
    components: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Any, dict[str, Chunk], str]:
    """Phase 6E: router pipeline over remote shards (docker-compose.shards.yml).

    The router embeds the query once, fans out to all shards, and keeps the
    full chunk store for citations; shards own the actual indexes.
    """
    from tracerag.shard.router import HTTPShardClient, ShardedRetriever

    urls = [u.strip() for u in settings.shards.split(",") if u.strip()]
    if not urls:
        raise RuntimeError("shards setting is set but contains no shard URLs")
    comps = dict(components or {})
    if "embedder" not in comps:
        comps["embedder"] = overrides.get("embedder") or _make_embedder(settings, None)
    if "reranker" not in comps:
        comps["reranker"] = overrides.get("reranker") or _make_reranker(settings)
    if "llm" not in comps:
        comps["llm"] = overrides.get("llm") or _make_llm(settings)
    lookup: dict[int, Chunk] = {}
    by_id: dict[str, Chunk] = {}
    for c in store.iter_chunks():
        lookup[_vid(c.id)] = c
        by_id[c.id] = c
    clients = [
        HTTPShardClient(f"shard-{i}", u, settings.internal_api_key, settings.shard_timeout_s)
        for i, u in enumerate(urls)
    ]
    retriever = ShardedRetriever(
        clients, comps["embedder"], rrf_k=settings.rrf_k, timeout_s=settings.shard_timeout_s
    )
    version = f"sharded:{len(clients)}"
    pipeline = RAGPipeline(
        # ShardedRetriever satisfies the same search() contract as
        # HybridRetriever; RAGPipeline's annotation stays unchanged.
        retriever=cast(Any, retriever),
        reranker=comps["reranker"],
        llm=comps["llm"],
        cache=LRUCache(capacity=settings.cache_size),
        settings=settings,
        chunk_lookup=lookup.get,
        index_version=version,
    )
    return comps, pipeline, by_id, version


def _make_embedder(settings: Settings, vi: Any) -> Any:
    from tracerag.index.embedder import FakeEmbedder, SentenceTransformerEmbedder

    if settings.use_fakes:
        dim = int(vi._vecs.shape[1]) if hasattr(vi, "_vecs") else 32
        return FakeEmbedder(dim=dim)
    return SentenceTransformerEmbedder()


def _make_reranker(settings: Settings) -> Any:
    from tracerag.retrieval.rerank import CrossEncoderReranker, FakeReranker

    if settings.use_fakes:
        return FakeReranker()
    return CrossEncoderReranker(settings.rerank_model)


def _make_llm(settings: Settings) -> Any:
    from tracerag.generation.llm import FakeLLM, get_llm

    if settings.use_fakes or settings.use_fakes_for_llm_only:
        # Load-test path: scripted answer + simulated latency, never a paid call.
        return FakeLLM(
            outputs=["Insufficient evidence in the provided documents to answer."],
            latency_ms=settings.fake_llm_latency_ms,
        )
    return get_llm(settings)


def swap_pipeline(app: Any, pipeline: Any, version: str, by_id: dict[str, Chunk]) -> None:
    """Reference swap: in-flight queries keep the old pipeline; cache is fresh."""
    with app.state.swap_lock:
        app.state.pipeline = pipeline
        app.state.index_version = version
        app.state.chunks_by_id = by_id
    metrics.set_index(version, len(by_id))


def _rebuild_staging_index(settings: Settings, store: Store, staging_base: str) -> str:
    """Embed ALL chunks into a fresh vector+BM25 pair in the staging bundle."""
    chunks = list(store.iter_chunks())
    ids = [_vid(c.id) for c in chunks]
    from tracerag.index.embedder import SentenceTransformerEmbedder

    def _build(embedder: Any, vector_type: str) -> Any:
        vi = _load_vector_cls(vector_type)()
        if ids:
            vecs = embedder.embed([c.text for c in chunks])
            vi.add(ids, vecs)
        return vi

    with open(f"{settings.index_dir}.manifest.json") as f:
        vector_type = str(json.load(f)["vector_type"])
    live_vi, _ki, _m = IndexBundle.load(
        settings.index_dir, _load_vector_cls(vector_type), settings.embedding_model
    )
    embedder: Any
    if settings.use_fakes:
        from tracerag.index.embedder import FakeEmbedder

        embedder = FakeEmbedder(dim=int(live_vi._vecs.shape[1]))
    else:
        embedder = SentenceTransformerEmbedder()
    vi = _build(embedder, vector_type)
    ki = BM25Index()
    if ids:
        ki.add(ids, [c.text for c in chunks])
    return IndexBundle.save(
        staging_base, vector_index=vi, keyword_index=ki, embedding_model=settings.embedding_model
    )


def run_ingest_job(
    settings: Settings,
    store: Store,
    components: dict[str, Any],
    app: Any,
    source: Path,
    progress: ProgressFn,
) -> dict[str, Any]:
    """Ingest files into the live store, rebuild the index in staging, swap."""
    progress(0.05)
    report = ingest_path(source, store)
    if report.files_ok == 0:
        raise RuntimeError(f"ingest failed for all files: {'; '.join(report.errors) or 'unknown'}")
    progress(0.5)
    job_dir = settings.index_dir + ".staging"
    Path(job_dir).parent.mkdir(parents=True, exist_ok=True)
    staging = f"{job_dir}-{uuid.uuid4().hex[:8]}"
    _rebuild_staging_index(settings, store, staging)
    progress(0.85)
    # atomic per-file replace: staging bundle files -> live bundle paths, so a
    # restart loads the new bundle; the in-memory swap below is the real barrier.
    import glob

    for src_path in sorted(glob.glob(staging + "*")):
        suffix = src_path[len(staging) :]
        os.replace(src_path, settings.index_dir + suffix)
    _c, pipeline, by_id, version = assemble_pipeline(
        settings, settings.index_dir, store, {}, components=components
    )
    swap_pipeline(app, pipeline, version, by_id)
    progress(1.0)
    return {**asdict(report), "index_version": version}


def _documents_from_store(store: Store) -> dict[str, str]:
    """Reconstruct source -> full text from the chunk store (for eval runner)."""
    sources = {doc_id: source for doc_id, source in store.list_documents()}
    texts: dict[str, list[tuple[int, str]]] = {}
    for c in store.iter_chunks():
        texts.setdefault(c.doc_id, []).append((c.start, c.text))
    return {
        sources[d]: "\n".join(t for _s, t in sorted(parts))
        for d, parts in texts.items()
        if d in sources
    }


def run_eval_job(
    settings: Settings,
    store: Store,
    components: dict[str, Any],
    config_data: dict[str, Any],
    split: str,
    progress: ProgressFn,
) -> dict[str, Any]:
    from tracerag.eval.golden import load_golden
    from tracerag.eval.judge import LLMJudge
    from tracerag.eval.runner import EvalConfig, run_eval

    items = load_golden(settings.golden_path, split)
    if not items:
        raise RuntimeError(f"no golden items for split {split!r} in {settings.golden_path}")
    progress(0.1)
    documents = _documents_from_store(store)
    cfg = EvalConfig(**config_data)
    judge = LLMJudge(components["llm"])
    run = run_eval(
        cfg,
        split,
        items,
        documents,
        embedder=components["embedder"],
        reranker=components["reranker"],
        llm=components["llm"],
        judge=judge,
        index_dir=settings.eval_index_dir,
        db_path=settings.db_path,
    )
    progress(1.0)
    return {
        "run_id": run.run_id,
        "config_hash": run.config_hash,
        "index_version": run.index_version,
        "aggregates": run.aggregates,
    }
