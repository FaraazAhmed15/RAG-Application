# TraceRAG: master context (READ THIS FIRST, then only the doc your task needs)

**What:** From-scratch RAG engine (own HNSW + BM25 + hybrid fusion) with built-in evaluation that labels WHY an answer failed (chunking / retrieval / ranking / generation).
**Why it matters:** proves internals (IIT-style depth) + production habits (MNC-style rigor): benchmarks, evals, observability, scalability limits.
**Not building from scratch:** embedding model, reranker, LLM (use pretrained behind interfaces).

## Stack
Python 3.11, numpy, sentence-transformers (small embedding model), FastAPI, SQLite (dev) -> Postgres, Docker, pytest, ruff, Streamlit dashboard, Locust. FAISS is a BASELINE ONLY (benchmarks), never in the serving path.

## Token-saving rules for the AI (follow strictly)
1. Read only the doc matching the task (index below). Do not re-read files already in context.
2. Output diffs or changed files only. No restating the spec, no long explanations.
3. Tests first, then code. One module per task. Keep each file < 300 lines.
4. No new dependency without a line in `docs/DECISIONS.md`.
5. Respect interfaces in `docs/ARCHITECTURE.md`; never change a signature silently.
6. After a task: run `make check` (lint + tests), report pass/fail in 3 lines max.
7. If the spec is ambiguous, ask ONE question; otherwise pick the simplest option and log it in DECISIONS.md.

## Doc index (task -> file)
| Task | Read |
|---|---|
| Layout, interfaces, data flow | docs/ARCHITECTURE.md |
| HNSW, BM25, heap, LRU, RRF | docs/DATA_STRUCTURES.md |
| Golden set, metrics, failure labels, CI gates | docs/EVALUATION.md |
| Endpoints, schemas, errors | docs/API.md |
| Benchmarks, limits, scaling plan | docs/SCALABILITY.md |
| What to do next, status | docs/ROADMAP.md |
| Past choices | docs/DECISIONS.md |
| Sharding (Phase 6E) | docs/SHARDING.md |
| Reusable prompts | docs/PROMPT_TEMPLATES.md |

## Repo layout
```
src/tracerag/
  ingest/      parsers.py chunker.py dedup.py
  index/       brute.py hnsw.py bm25.py topk.py cache.py persist.py
  retrieval/   hybrid.py rerank.py
  shard/       shard.py router.py server.py split.py
  generation/  llm.py prompts.py guardrails.py
  eval/        golden.py metrics.py judge.py failure.py runner.py
  api/         main.py schemas.py deps.py
  obs/         logging.py metrics.py
  config.py
tests/  benchmarks/  data/  dashboards/  docker/  docs/
```

## Commands (Makefile)
`make setup` install | `make check` ruff + pytest | `make eval` run eval suite | `make bench` run benchmarks | `make serve` API | `make dash` dashboard

## Definition of done (per module)
Typed, tested, logged, documented in 3 lines max, no TODOs, passes `make check`.

## Non-negotiables
- HNSW correctness is always verified against brute force (recall@10 >= 0.95 on test data).
- Every query logs: id, latency per stage, retrieved chunk ids, answer, cost.
- Never claim scale that was not benchmarked.
