# Load testing (Phase 6D)

Reproducible load tests of POST /query against a locally launched API server.
Numbers are **relative** (comparison between cells), not absolute SLAs.

## Prerequisites
- venv with dev extras installed (`make setup`): locust + psutil.
- An ingested index bundle at `data/index` (`data/index.manifest.json`) and its
  SQLite db (`data/tracerag.db`).
- Dev questions in the golden set (`data/golden/golden.jsonl`, split=dev).
- An API key: pass `--api-key` or set `TRACERAG_API_KEYS`.

## Reproduce
```bash
python -m benchmarks.load.run_matrix --api-key <key>   # prints the matrix + ETA
python -m benchmarks.load.run_matrix --api-key <key> --yes   # actually runs
```
Matrix: users {1,5,10,25,50} x class {cold,warm} x fake_llm_latency_ms {0,800}
x workers {1,2}; each cell = 30 s discarded warmup + 180 s measured run.
Flags (`--users --classes --latencies --workers --warmup --duration --port --out`)
shrink the matrix for a quick pass.

The server always runs with `TRACERAG_USE_FAKES_FOR_LLM_ONLY=true` and
`TRACERAG_BENCHMARK_MODE=true` (rate limiting OFF; the API logs a loud
warning). A real paid LLM is never called. `fake_llm_latency_ms=0` isolates
retrieval + API overhead; `800` simulates a typical LLM. ColdUser sends unique
lightly-varied dev questions (cache misses); WarmUser repeats a small pool
(cache hits). Think time defaults to 1-5 s (`TRACERAG_LOAD_THINK_MIN/MAX`).

## Machine specs
The environment used for the published numbers lives in docs/SCALABILITY.md
("Hardware and software environment"); this file stays tool-focused. Numbers
are only comparable across cells run on one machine (see Caveats below).

## Outputs
- `reports/load_matrix/<ts>/matrix.csv`: per cell - requests, RPS, p50/p95/p99,
  error rate, abstain rate (counted separately from errors), server CPU
  mean/max, tree RSS max.
- `reports/load_matrix/<ts>/saturation.csv`: first user count per configuration
  where p95 > 2x the single-user p95 OR error rate > 1%.

## Caveats
- Client and server share one machine; locust's own CPU and the psutil
  sampler compete with the server. Numbers are comparable across cells, not
  against production.
- The real embedder + reranker load at server startup (first run downloads
  weights to the local HF cache); wait for /health is generous (300 s).
- FakeLLM latency is `time.sleep`, which holds a threadpool worker like a
  real LLM call would, but with zero token-generation variance.
- A single uvicorn worker means the in-process LRU cache serves all cold/warm
  hits; 2 workers each keep a private cache (documented in docker/entrypoint.sh).
