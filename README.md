# TraceRAG

A RAG engine with its own HNSW vector index, BM25 and hybrid (RRF) fusion, plus built-in evaluation that labels **why** an answer failed (chunking / retrieval / ranking / generation). Embeddings, reranking and the LLM are pretrained components behind typed interfaces. Every query records a trace: per-stage latency, retrieved ids, answer and cost.

> **Status:** V1 is working end to end. V2 (guardrail hardening, QLoRA fine-tuning, a larger evaluation) is planned, not started. See [Limitations](#limitations) for what is and is not proven.

## What it does

Ask questions over your own PDF / Markdown / text / HTML files and get answers with citations. If the retrieved text does not support an answer, the system abstains.

```text
ingest -> chunk -> embed -> HNSW + BM25 -> RRF fusion -> cross-encoder rerank -> LLM (cited answer)
```

Also included:

- Input guardrails and PII redaction
- A FastAPI service with API-key auth and rate limiting
- Background ingestion with safe index swaps
- A Streamlit trace dashboard
- Prometheus metrics
- Index benchmarks and load tests

## Quick start (local, Linux / WSL)

Needs Python 3.11+ and [Ollama](https://ollama.com/). No paid API key is required.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pip install python-multipart          # needed by the upload endpoint

export TRACERAG_API_KEYS=changeme     # any string; sent as the X-API-Key header

# 1. sample data: a synthetic 40-document corpus, then re-embed it with the real model
python scripts/setup_loadtest_data.py
python scripts/rebuild_index_real.py  # first run downloads the MiniLM models

# 2. a local LLM
ollama pull gemma3:4b
export TRACERAG_LLM_NAME=gemma3:4b
export TRACERAG_LLM_TIMEOUT_S=180     # the first call loads the model into memory

# 3. serve
uvicorn tracerag.api.main:app --port 8000
```

Ingest your own file, then ask about it:

```bash
curl -X POST localhost:8000/ingest -H "X-API-Key: changeme" -F "file=@yourfile.pdf"
curl localhost:8000/health
curl -X POST localhost:8000/query -H "X-API-Key: changeme" -H "Content-Type: application/json" \
  -d '{"question":"What does the document say about ...?"}'
```

**Notes:**

- Only local Ollama models are supported as the LLM, at `http://localhost:11434`. Any other model name (including the default `gpt-4o-mini`) stops the server at startup.
- Scanned PDFs without selectable text are not supported (no OCR).
- The first query is slow on CPU (models load); later queries are faster.

## Development

```bash
make check   # ruff + format + mypy + pytest
make bench   # smoke index benchmark (n=10k, brute + hnsw)
make dash    # Streamlit dashboard (needs data/tracerag.db)
python scripts/run_eval.py --ollama-model gemma3:4b   # end-to-end evaluation
```

## Results (measured)

Sources and caveats are in [`docs/SCALABILITY.md`](docs/SCALABILITY.md) and [`docs/OPTIMIZATION_LOG.md`](docs/OPTIMIZATION_LOG.md).

- **Recall:** HNSW recall@10 vs brute force is 0.9960 at n=10k and 0.9500 at n=50k (ef=50), on clustered 384-dim synthetic data. It meets the >= 0.95 target up to 50k, and sits exactly on the line at 50k with ef=50 (`reports/index_bench/`).
- **Index build:** The optimization cut build time about 34% (61.6 s -> 40.9 s at n=20k, one machine, single run) with recall@10 unchanged at about 0.99 (`docs/OPTIMIZATION_LOG.md`).
- **Cache under load:** Warm p50 is about 5 ms vs cold about 807 ms at 25 concurrent users (8.4 req/s, 2 vCPU). This load test used simulated models, so it measures the serving and cache path, not model speed. In CPU-only tests with a local 4B model, a first query took tens of seconds (`reports/load_matrix/coldwarm/matrix.csv`).

![ANN trade-off](reports/scalability/tradeoff_recall_latency.png)
![Load: throughput and p95 vs users](reports/scalability/load_throughput_p95.png)

## Evaluation status

The tooling is complete: golden-set loader and validator, recall / MRR / nDCG, an LLM judge with human-review export, a failure classifier, an ablation planner and CI gates.

The V1 golden set (`scripts/setup_loadtest_data.py`) is a 16-question synthetic **smoke test**: one question template with the same gold answer. Its numbers show the pipeline runs end to end; they are not a quality benchmark.

While running it, I found and fixed a bug that made recall always read 0, and saw that the small judge model gave different verdicts to identical answers. Fixing these (a larger hand-verified golden set, a deterministic judge) is the first step of V2.

## Run with Docker

```bash
cp .env.example .env       # fill in TRACERAG_API_KEYS (required by entrypoint)
make docker-build          # builds tracerag-api + tracerag-dashboard images
make up                    # docker compose up -d (api :8000, dashboard :8501)
make logs                  # follow logs
make down                  # stop and remove containers
make smoke                 # start stack, wait for /health, one /query with fakes, tear down
```

- Images are multi-stage (`docker/Dockerfile`, targets `runtime-api` / `runtime-dashboard`) on `python:3.11.11-slim-bookworm`, non-root user, CPU-only PyTorch wheels by default.
- GPU build: set `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121`.
- Data (SQLite + index) and model cache live in named volumes `tracerag-data` / `model-cache`. The dashboard mounts the data volume read-only.
- Secrets come only from `.env` (never committed, never baked into images).

> **Note:** Docker currently runs with simulated models (`TRACERAG_USE_FAKES=true` in `.env`), because the Ollama address is fixed to localhost and a container cannot reach Ollama on the host. For real answers, use the local [Quick start](#quick-start-local-linux--wsl) above.

## Limitations

- LLM support is local Ollama only, at a fixed address.
- The evaluation set is small and synthetic (see above); faithfulness and failure labels depend on a small judge model and are not yet reliable.
- The failure classifier matches gold chunks by sequence number, not by document, so it can be too lenient. Not yet fixed.
- `test_swap_during_concurrent_queries` fails intermittently on slow machines (SQLite lock timeout); the other tests pass consistently.
- The HNSW index is pure Python + NumPy; FAISS is used only as a benchmark baseline.

## Roadmap (V2, planned)

- **Stronger guardrails:** prompt-injection defenses, output checks for unsupported claims, refusal policies, source-grounding checks.
- **QLoRA fine-tuning** of a small open-source model, compared against the base model.
- **A larger hand-verified evaluation:** recall, answer correctness, citation accuracy, guardrail false-positive rate, latency and memory, with reproducible runs.
