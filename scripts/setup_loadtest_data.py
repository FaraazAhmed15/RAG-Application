"""One-off fixture builder for the load-test environment (Phase 6F).

Creates the corpus (data/loadtest_docs/*.md), ingests it into
data/tracerag.db, builds the index bundle at data/index with the
FakeEmbedder (32-dim; the real embedder is unavailable in this sandbox) and
writes data/golden/golden.jsonl dev questions for the locustfile query pool.

Run: python scripts/setup_loadtest_data.py   (idempotent: wipes and rebuilds)
"""

from __future__ import annotations

import json
from pathlib import Path

from tracerag.config import get_settings
from tracerag.index.bm25 import BM25Index
from tracerag.index.brute import BruteForceIndex
from tracerag.index.embedder import FakeEmbedder
from tracerag.index.persist import IndexBundle
from tracerag.ingest.pipeline import ingest_path
from tracerag.ingest.store import Store

N_DOCS = 40
TOPICS = [
    "retrieval augmented generation",
    "vector similarity search",
    "approximate nearest neighbors",
    "hierarchical navigable small world graphs",
    "bm25 ranking function",
    "reciprocal rank fusion",
    "cross-encoder reranking",
    "text chunking strategies",
    "embedding models",
    "citation extraction",
    "hallucination reduction",
    "query rewriting",
    "semantic caching",
    "hybrid search",
    "latency budgets",
    "token accounting",
    "guardrails for llm output",
    "prompt injection defense",
    "evaluation metrics",
    "failure attribution",
]

CORPUS_DIR = Path("data/loadtest_docs")
GOLDEN_PATH = Path("data/golden/golden.jsonl")


def write_corpus() -> list[tuple[Path, str]]:
    """40 markdown docs; each topic appears in 2 docs with distinct phrasing."""
    pairs: list[tuple[Path, str]] = []
    for i in range(N_DOCS):
        topic = TOPICS[i % len(TOPICS)]
        variant = i // len(TOPICS)
        text = (
            f"# {topic.capitalize()} (note {variant + 1})\n\n"
            f"This document discusses {topic} as used in the TraceRAG engine. "
            f"{topic.capitalize()} matters because retrieval quality decides end-to-end "
            f"answer quality, and the engine measures it per stage.\n\n"
            f"## Approach\n\nThe engine implements {topic} with deterministic components so "
            f"every benchmark run is reproducible on the same hardware and seed. "
            f"Variant {variant + 1} of this note adds detail about how {topic} interacts with "
            f"the rest of the pipeline: ingest, index, retrieve, rerank and generate.\n\n"
            f"## Measurements\n\nLatency and recall for {topic} are recorded per query in the "
            f"trace store, so regressions are attributable to a stage instead of the system.\n"
        )
        path = CORPUS_DIR / f"note_{i:02d}_{topic.replace(' ', '_')}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        pairs.append((path, text))
    return pairs


def main() -> int:
    settings = get_settings()
    for stale in ("data/tracerag.db", "data/index.vector.vecs.npy", "data/index.vector.ids.npy",
                  "data/index.bm25.meta.json"):
        Path(stale).unlink(missing_ok=True)
    Path("data/index.manifest.json").unlink(missing_ok=True)

    docs = write_corpus()
    store = Store(settings.db_path)
    report = ingest_path(CORPUS_DIR, store)
    print(f"ingested files_ok={report.files_ok} chunks={report.chunks_added}")

    chunks = list(store.iter_chunks())
    from tracerag.api.jobs import _vid

    # Serving-side lookup (jobs.assemble_pipeline) keys on sha256(chunk_id);
    # the bundle must use the SAME id space or every lookup misses.
    ids = [_vid(c.id) for c in chunks]
    emb = FakeEmbedder(dim=32)
    vi = BruteForceIndex()
    vi.add(ids, emb.embed([c.text for c in chunks]))
    ki = BM25Index()
    ki.add(ids, [c.text for c in chunks])
    version = IndexBundle.save(
        "data/index", vector_index=vi, keyword_index=ki, embedding_model=settings.embedding_model
    )
    print(f"bundle data/index index_version={version} chunks={len(chunks)}")

    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (path, text) in enumerate(docs[:16]):
        quote = "recorded per query in the trace store, so regressions are attributable to a stage"
        start = text.index(quote)
        rows.append(
            {
                "id": f"load-dev-{i:02d}",
                "question": f"how does the engine measure {TOPICS[i % len(TOPICS)]}?",
                "answer": "Per query in the trace store, with per-stage latency and recall.",
                "type": "factoid",
                "split": "dev",
                "evidence": [
                    {"source": path.name, "start": start, "end": start + len(quote), "text": quote}
                ],
            }
        )
    GOLDEN_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    print(f"golden dev questions: {len(rows)} -> {GOLDEN_PATH}")
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
