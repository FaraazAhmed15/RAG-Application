# Roadmap

## Phase 0 — Skeleton (done)
- [x] Repo layout, pyproject, Makefile, CI, config, types, interfaces

## Phase 1 — Ingest
- [x] Parsers (pdf/html/md/txt, headers/footers, sections) — Phase 1A
- [x] StructureAwareChunker (sentence packing, overlap, atomic blocks) — Phase 1A
- [x] Bloom-filter dedup + SQL storage (Store) — Phase 1B
- [x] Ingestion pipeline with incremental re-ingest — Phase 1B
- [x] Embedding + vector/BM25 indexing at ingest time — Phase 2A (embed_all_chunks hook)

## Phase 2 — Index
- [x] BruteForceIndex, HNSWIndex (recall vs brute force >= 0.95) — Phase 2A/2B
- [x] Embedding at ingest (embed_all_chunks pipeline hook) — Phase 2A
- [x] BM25 index, top-k heap — Phase 2C
- [x] Hybrid RRF fusion, LRU query cache, index bundle persistence — Phase 2D

## Phase 3 — Retrieval
- [x] Hybrid retrieval + RRF fusion — Phase 2D
- [x] Reranker integration (NoOp/Fake/CrossEncoder) — Phase 3A
- [x] LLM layer (Ollama, retries, FakeLLM) — Phase 3A
- [x] Prompts, citation parsing, evidence gate — Phase 3B
- [x] Guardrails (injection/PII/output) + end-to-end pipeline with tracing — Phase 3C

## Phase 4 — Generation & serving
- [x] LLM adapter, prompts, citations — Phase 3A/3B
- [x] FastAPI endpoints (/query, /trace/{id}, /health), request ids, structured logs — Phase 5A
- [x] Background ingest/eval jobs + safe index swap — Phase 5B
- [x] Structured logging, redaction, Prometheus metrics — Phase 5C
- [x] Streamlit dashboard (overview, query inspector, eval, index/jobs) — Phase 5D

## Phase 5 — Evaluation & benchmarks
- [x] Golden set, metrics, failure labels, eval runner — Phase 4A-4D
- [x] Locust + FAISS-baseline benchmarks, scaling report — Phase 6A/6D/6F

## Phase 6 — Performance & scale
- [x] Index benchmark harness (synthetic clustered data, brute/hnsw/faiss CSV+JSON artifacts) — 6A
- [x] HNSW cProfile + targeted optimization (build -34%, recall identical) — 6B
- [x] Reproducible load-test matrix (users x cold/warm x LLM latency x workers) + saturation detection — 6D
- [x] Sharded retriever (doc-hash partitioning, global BM25 stats, partial failures) + 2-shard demo — 6E
- [x] Scalability report: measured charts (benchmarks/report.py) + docs/SCALABILITY.md — 6F

## Skipped on purpose
- numba JIT for HNSW hot loops (6B option f): build-time speedup was already achieved
  without it and it would add a new dependency; pure-NumPy path stays the only path.
- int8 / product quantization: not implemented and therefore "not measured" in the
  scalability report; peak RAM at n=50k is far from the 3.9 GB sandbox ceiling, so the
  pressure to quantize does not exist yet. Revisit at 10M+ vectors (see SCALABILITY.md).
- FAISS multithreaded builds as a comparison point: faiss runs single-threaded
  (omp_set_num_threads(1)) so latency/build are comparable with our pure-Python indexes;
  its multithreaded numbers would not be comparable and are excluded by design.
- n >= 100k benchmark cells: the sandbox (2 vCPU) needs hours for the HNSW build at
  100k with runs=2; the scaling curves stop at the measured n=50k and the doc says so.
- Real-embedder load test: run with full fakes (TRACERAG_LOAD_FULL_FAKES) because the
  sandbox's torch install is broken; numbers measure API+retrieval+fusion+rerank
  overhead plus simulated LLM latency, not embedding compute.
- Shard replication, rebalancing, resharding without rebuild, ingest-time consistency:
  explicitly out of scope in docs/SHARDING.md.
