"""Eval runner (Phase 4D): build a pipeline per config, run the golden set, persist.

- One index directory per config hash (``<index_dir>/<config_hash>``): chunking changes
  never overwrite the main index; gold chunk mappings are recomputed per chunking.
- Deterministic + resumable: per-item results are cached in SQLite keyed by
  (config_hash, split, question_id); completed questions are skipped (no LLM calls).
- Refuses split="test" for configs flagged tuned_on_test; warns when the same config hash
  already ran on test more than once.
- Judge/LLM calls are retried upstream (OllamaLLM backoff); failures are recorded per item
  instead of aborting. Optional rate limiting between questions.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import subprocess  # nosec B404 - fixed argv, no shell
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from tracerag.config import Settings
from tracerag.eval.failure import JudgeOutcome, Label, classify
from tracerag.eval.failure import breakdown as failure_breakdown
from tracerag.eval.golden import GoldenItem, map_gold_chunks
from tracerag.eval.judge import LLMJudge
from tracerag.eval.metrics import abstention_metrics, aggregate, ndcg_at_k, recall_at_k
from tracerag.generation.llm import LLMUnavailable
from tracerag.index.bm25 import BM25Index
from tracerag.index.brute import BruteForceIndex
from tracerag.index.cache import LRUCache
from tracerag.index.persist import IndexBundle
from tracerag.ingest.chunker import StructureAwareChunker
from tracerag.interfaces import LLM, Embedder, Reranker
from tracerag.pipeline import RAGPipeline
from tracerag.retrieval.hybrid import HybridRetriever
from tracerag.retrieval.rerank import NoOpReranker
from tracerag.types import Chunk, Trace

logger = logging.getLogger(__name__)
METRIC_KS = (1, 5, 10)


@dataclass
class EvalConfig:
    chunk_size: int = 512
    chunk_overlap: int = 64
    mode: str = "hybrid"  # vector | bm25 | hybrid
    rerank: bool = True
    ef_search: int = 50
    tuned_on_test: bool = False

    def config_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class ItemResult:
    question_id: str
    question: str
    question_type: str
    answer: str
    abstained: bool
    abstain_reason: str | None
    gold_chunk_ids: list[str]
    retrieved_ids: list[str]
    reranked_ids: list[str]
    metrics: dict[str, float]
    verdict: str | None
    reason: str
    faithfulness: float | None
    failure_label: str
    evidence: dict[str, object]
    latency_ms: float

    def scores(self) -> dict[str, float]:
        return {**self.metrics, "faithfulness": self.faithfulness or 0.0}


@dataclass
class EvalRun:
    run_id: str
    config: EvalConfig
    config_hash: str
    split: str
    index_dir: str
    index_version: str
    git_commit: str
    timestamp: str
    items: list[ItemResult] = field(default_factory=list)
    aggregates: dict[str, object] = field(default_factory=dict)


def _doc_id(text: str) -> str:
    return "doc-" + hashlib.sha256(text.encode()).hexdigest()[:12]


def _vid(chunk_id: str) -> int:
    return int(hashlib.sha256(chunk_id.encode()).hexdigest()[:15], 16)


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        return ""


class RunStore:
    """SQLite persistence for runs + the per-item resume cache."""

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS eval_runs (
                run_id TEXT PRIMARY KEY, config_json TEXT, config_hash TEXT,
                index_version TEXT, git_commit TEXT, split TEXT, timestamp TEXT,
                items_json TEXT, aggregates_json TEXT, accepted INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS eval_items (
                config_hash TEXT, split TEXT, question_id TEXT, payload_json TEXT,
                PRIMARY KEY (config_hash, split, question_id)
            );
            """
        )
        self.conn.commit()

    def save_item(self, config_hash: str, split: str, item: ItemResult) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO eval_items VALUES (?, ?, ?, ?)",
            (config_hash, split, item.question_id, json.dumps(asdict(item))),
        )
        self.conn.commit()

    def load_item(self, config_hash: str, split: str, question_id: str) -> ItemResult | None:
        row = self.conn.execute(
            "SELECT payload_json FROM eval_items WHERE config_hash=? AND split=? AND question_id=?",
            (config_hash, split, question_id),
        ).fetchone()
        if row is None:
            return None
        d = json.loads(row["payload_json"])
        d["evidence"] = d.get("evidence") or {}
        return ItemResult(**d)

    def save_run(self, run: dict[str, object]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO eval_runs VALUES (?,?,?,?,?,?,?,?,?,0)",
            (
                str(run["run_id"]),
                str(run["config_json"]),
                str(run["config_hash"]),
                str(run["index_version"]),
                str(run["git_commit"]),
                str(run["split"]),
                str(run["timestamp"]),
                json.dumps(run.get("items", [])),
                json.dumps(run["aggregates"]),
            ),
        )
        self.conn.commit()

    def list_runs(self) -> list[dict[str, object]]:
        rows = self.conn.execute("SELECT * FROM eval_runs").fetchall()
        return [dict(r) for r in rows]

    def get_run(self, run_id: str) -> dict[str, object] | None:
        row = self.conn.execute("SELECT * FROM eval_runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["aggregates"] = json.loads(d["aggregates_json"])
        d["items"] = json.loads(d["items_json"])
        d["config"] = json.loads(d["config_json"])
        return d

    def accept(self, run_id: str) -> None:
        self.conn.execute("UPDATE eval_runs SET accepted=0")
        self.conn.execute("UPDATE eval_runs SET accepted=1 WHERE run_id=?", (run_id,))
        self.conn.commit()

    def latest_accepted(self) -> dict[str, object] | None:
        row = self.conn.execute(
            "SELECT * FROM eval_runs WHERE accepted=1 ORDER BY timestamp DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["aggregates"] = json.loads(d["aggregates_json"])
        return d

    def test_run_count(self, config_hash: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM eval_runs WHERE split='test' AND config_hash=?",
            (config_hash,),
        ).fetchone()
        return int(row["n"])


def _build_index(
    config: EvalConfig,
    documents: dict[str, str],
    embedder: Embedder,
    index_dir: str,
    vector_index_factory: Callable[[list[int], Any, int], Any] | None = None,
) -> tuple[dict[str, list[Chunk]], dict[int, Chunk], Any, Any, str, str]:
    """Chunk + index into <index_dir>/<config_hash>.

    Returns (doc->chunks, vid->chunk, vector_index, keyword_index, version, dir).
    Default vector index is exact BruteForceIndex; pass vector_index_factory(ids, vecs,
    ef_search) for HNSW runs (FAISS is never in the eval path).
    """
    out_dir = str(Path(index_dir) / config.config_hash())
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    from tracerag.types import Document

    chunks_by_doc: dict[str, list[Chunk]] = {}
    all_chunks: list[Chunk] = []
    chunker = StructureAwareChunker(config.chunk_size, config.chunk_overlap)
    for source, text in sorted(documents.items()):
        doc = Document(id=_doc_id(text), source=source, text=text)
        cs = chunker.chunk(doc)
        chunks_by_doc[source] = cs
        all_chunks.extend(cs)
    ids = [_vid(c.id) for c in all_chunks]
    texts = [c.text for c in all_chunks]
    vecs = embedder.embed(texts) if ids else None
    if vector_index_factory is not None and ids and vecs is not None:
        vi = vector_index_factory(ids, vecs, config.ef_search)
    else:
        vi = BruteForceIndex()
        if ids and vecs is not None:
            vi.add(ids, vecs)
    ki = BM25Index()
    if ids:
        ki.add(ids, texts)
    version = IndexBundle.save(out_dir, vector_index=vi, keyword_index=ki, embedding_model="eval")
    lookup: dict[int, Chunk] = {_vid(c.id): c for c in all_chunks}
    return chunks_by_doc, lookup, vi, ki, version, out_dir


def _seq(chunk_id: str) -> int | None:
    try:
        return int(chunk_id.rsplit("-", 1)[-1])
    except ValueError:
        return None


def _metrics(trace: Trace, gold_seqs: set[int]) -> dict[str, float]:
    from tracerag.eval.metrics import mrr

    m: dict[str, float] = {}
    for k in METRIC_KS:
        m[f"recall@{k}"] = recall_at_k(trace.retrieved_ids, gold_seqs, k)
    m["mrr"] = mrr(trace.retrieved_ids, gold_seqs)
    m["ndcg@10"] = ndcg_at_k(trace.retrieved_ids, gold_seqs, 10)
    return m


def run_eval(
    config: EvalConfig,
    split: str,
    items: list[GoldenItem],
    documents: dict[str, str],
    *,
    embedder: Embedder,
    reranker: Reranker,
    llm: LLM,
    judge: LLMJudge,
    index_dir: str = "eval_indexes",
    db_path: str = "eval_runs.db",
    smoke_n: int | None = None,
    rate_limit_s: float = 0.0,
    vector_index_factory: Callable[[list[int], Any, int], Any] | None = None,
) -> EvalRun:
    """Run one eval config over one split (see module docstring for guarantees)."""
    if split == "test" and config.tuned_on_test:
        raise ValueError("refusing to run split=test with a config flagged tuned_on_test")
    store = RunStore(db_path)
    if split == "test" and store.test_run_count(config.config_hash()) >= 1:
        logger.warning(
            "config hash %s already ran on the test split more than once; "
            "repeated test-split runs risk overfitting by inspection",
            config.config_hash(),
        )
    if smoke_n:
        items = items[:smoke_n]
    settings = Settings()
    reranker_used: Reranker = reranker if config.rerank else NoOpReranker()
    chunks_by_doc, lookup, vi, ki, version, out_dir = _build_index(
        config, documents, embedder, index_dir, vector_index_factory
    )
    retriever = HybridRetriever(
        vector_index=cast(Any, vi), keyword_index=cast(Any, ki), embedder=embedder, rrf_k=60
    )
    pipeline = RAGPipeline(
        retriever=retriever,
        reranker=reranker_used,
        llm=llm,
        cache=LRUCache(capacity=1),
        settings=settings,
        chunk_lookup=lookup.get,
        index_version=version,
    )
    run = EvalRun(
        run_id=uuid.uuid4().hex[:12],
        config=config,
        config_hash=config.config_hash(),
        split=split,
        index_dir=out_dir,
        index_version=version,
        git_commit=_git_commit(),
        timestamp=datetime.now(UTC).isoformat(),
    )
    abstain_pairs: list[tuple[bool, bool]] = []
    for it in items:
        cached = store.load_item(run.config_hash, split, it.id)
        if cached is not None:
            run.items.append(cached)
            abstain_pairs.append((it.type == "unanswerable", cached.abstained))
            continue
        if rate_limit_s:
            time.sleep(rate_limit_s)
        res = pipeline.answer(
            it.question, mode=config.mode, top_k=settings.rerank_k, rerank=config.rerank
        )
        trace = res.trace
        mapping = map_gold_chunks(it, chunks_by_doc.get(_source_of(it, documents), []))
        gold_ids = [
            c.id
            for c in chunks_by_doc.get(_source_of(it, documents), [])
            if _seq(c.id) in mapping.chunk_ids
        ]
        gold_seqs = set(mapping.chunk_ids)
        verdict = reason = None
        faith: float | None = None
        try:
            cor = judge.correctness(it.question, trace.answer, it.answer)
            if cor is not None:
                verdict, reason = cor.verdict, cor.reason
            faith_res = judge.faithfulness(trace.answer, _cited_texts(trace, lookup))
            faith = faith_res.score
        except LLMUnavailable:
            reason = "judge unavailable"
        outcome = JudgeOutcome(verdict=verdict, faithfulness=faith)
        label = classify(it, mapping, trace, outcome, settings)
        latency = sum(v for k, v in trace.stages.items() if k != "llm")
        item = ItemResult(
            question_id=it.id,
            question=it.question,
            question_type=it.type,
            answer=trace.answer,
            abstained=res.abstained,
            abstain_reason=trace.abstain_reason,
            gold_chunk_ids=gold_ids,
            retrieved_ids=list(trace.retrieved_ids),
            reranked_ids=list(trace.reranked_ids),
            metrics=_metrics(trace, gold_seqs),
            verdict=verdict,
            reason=reason or "",
            faithfulness=faith,
            failure_label=label.label,
            evidence=dict(label.evidence),
            latency_ms=latency,
        )
        store.save_item(run.config_hash, split, item)
        run.items.append(item)
        abstain_pairs.append((it.type == "unanswerable", res.abstained))
    run.aggregates = _aggregate(run.items, abstain_pairs)
    store.save_run(
        {
            "run_id": run.run_id,
            "config_json": json.dumps(asdict(config)),
            "config_hash": run.config_hash,
            "index_version": version,
            "git_commit": run.git_commit,
            "split": split,
            "timestamp": run.timestamp,
            "items": [asdict(i) for i in run.items],
            "aggregates": run.aggregates,
        }
    )
    return run


def _source_of(item: GoldenItem, documents: dict[str, str]) -> str:
    return item.evidence[0].source if item.evidence else next(iter(documents), "")


def _cited_texts(trace: Trace, lookup: dict[int, Chunk]) -> list[str]:
    out = []
    for cid in trace.citations:
        c = lookup.get(_vid(cid))
        if c is not None:
            out.append(c.text)
    return out


def _aggregate(
    items: list[ItemResult], abstain_pairs: list[tuple[bool, bool]]
) -> dict[str, object]:
    from tracerag.eval.failure import FailureLabel

    scores = [i.metrics["recall@10"] for i in items]
    faithful = [i.faithfulness for i in items if i.faithfulness is not None]
    lat = sorted(i.latency_ms for i in items)
    p95 = lat[int(0.95 * (len(lat) - 1))] if lat else 0.0
    labels = [
        FailureLabel(
            label=cast(Label, i.failure_label),
            question_type=i.question_type,
            id=i.question_id,
        )
        for i in items
    ]
    agg: dict[str, object] = {}
    for name, vals in (("recall@10", scores), ("faithfulness", faithful)):
        if vals:
            agg[name] = aggregate(vals)["all"]
        else:
            agg[name] = {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "n": 0}
    agg["abstention"] = abstention_metrics(abstain_pairs)
    agg["failure_breakdown"] = failure_breakdown(labels)
    agg["p95_retrieval_ms"] = p95
    return agg
