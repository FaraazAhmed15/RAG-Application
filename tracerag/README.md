# TraceRAG

From-scratch RAG engine with its own HNSW, BM25 and hybrid (RRF) fusion, plus built-in
evaluation that labels WHY an answer failed (chunking / retrieval / ranking / generation).
Embeddings, reranking and LLM are pretrained components behind typed interfaces.
Traces record per-stage latency, retrieved ids, answer and cost for every query.

## Setup

```bash
make setup   # install package + dev/bench deps
make check   # ruff check + format check + mypy + pytest
make eval    # run eval suite (needs an ingested index + golden set)
make bench   # smoke index benchmark (n=10k, brute+hnsw)
make dash    # Streamlit dashboard (needs data/tracerag.db)
# serve: uvicorn tracerag.api.main:app --workers 2 (see docker/ and docs/API.md)
```

## Results (measured, Phase 6F)

Three numbers that matter (sources and caveats in docs/SCALABILITY.md):

1. **Recall goal holds at every scale**: HNSW recall@10 vs brute force 0.9960 at n=10k
   and 0.9500 at n=50k (ef=50) on clustered 384-dim data (`reports/index_bench/`).
2. **The 6B optimization cut build time 34%** (61.6s -> 40.9s at n=20k) with recall
   bit-identical (0.9915) (`docs/OPTIMIZATION_LOG.md`).
3. **Warm-cache p50 ~5ms vs cold ~807ms at 25 concurrent users** (8.4 req/s on 2 vCPU,
   full-fakes load test) (`reports/load_matrix/coldwarm/matrix.csv`).

![ANN trade-off](reports/scalability/tradeoff_recall_latency.png)
![Load: throughput and p95 vs users](reports/scalability/load_throughput_p95.png)

## Run with Docker

```bash
cp .env.example .env       # fill in TRACERAG_API_KEYS (required by entrypoint)
make docker-build          # builds tracerag-api + tracerag-dashboard images
make up                    # docker compose up -d (api :8000, dashboard :8501)
make logs                  # follow logs
make down                  # stop and remove containers
make smoke                 # start stack, wait for /health, one /query with fakes, tear down
```

Images are multi-stage (`docker/Dockerfile`, targets `runtime-api` /
`runtime-dashboard`) on `python:3.11.11-slim-bookworm`, non-root user, CPU-only
PyTorch wheels by default. GPU build: set `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121`
(see the comment at the top of the Dockerfile). Data (SQLite + index) and model
cache live in named volumes `tracerag-data` / `model-cache`, so models download
once. The dashboard mounts the data volume read-only. Secrets come only from
`.env` (never committed, never baked into images). Smoke mode uses fakes: set
`TRACERAG_USE_FAKES=true` in `.env` before `make smoke`.
