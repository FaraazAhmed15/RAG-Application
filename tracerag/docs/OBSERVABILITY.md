# Observability (Phase 5C)

Prometheus metrics live in `src/tracerag/obs/metrics.py` (own registry); scrape `GET /metrics`
(key-protected by default, `TRACERAG_METRICS_PUBLIC=true` to expose). Structured JSON logs are
emitted by `src/tracerag/obs/logging.py`; every request gets one `query_completed` event with
stage latencies, cache hit, abstain flag, cost and token counts. All log records pass a
redaction filter (emails, phones/digit runs >=7, API-key/bearer-looking strings). Metric label
values are bounded enums only — never question text, query ids or user ids.

## Metrics

| Metric | Type | Answers |
|---|---|---|
| `tracerag_requests_total{endpoint,status}` | counter | Traffic per endpoint; 5xx/4xx share |
| `tracerag_request_latency_seconds{endpoint}` | histogram | Endpoint latency (p50/p95/p99) |
| `tracerag_stage_latency_seconds{stage}` | histogram | Which pipeline stage is slow (embed/vector/bm25/fuse/rerank/llm) |
| `tracerag_cache_hits_total` / `tracerag_cache_misses_total` | counter | Cache hit rate |
| `tracerag_abstain_total{reason}` | counter | Abstain rate; which reason dominates (low confidence, empty candidates, LLM down) |
| `tracerag_llm_tokens_total{direction}` | counter | Token spend (in/out) |
| `tracerag_llm_cost_total` | counter | USD spend per day (rate) |
| `tracerag_llm_errors_total` | counter | LLM outages after retries |
| `tracerag_jobs_total{type,status}` | counter | Ingest/eval job success and failure rates |
| `tracerag_index_chunks{index_version}` | gauge | Live index size; version bumps after swaps |

## Example alert conditions

1. **p95 LLM latency**: `histogram_quantile(0.95, rate(tracerag_stage_latency_seconds_bucket{stage="llm"}[10m])) > 3` for 10m.
2. **Abstain rate spike**: `rate(tracerag_abstain_total[10m]) / rate(tracerag_requests_total{endpoint="/query"}[10m]) > 0.5`.
3. **5xx rate**: `rate(tracerag_requests_total{status=~"5.."}[5m]) / rate(tracerag_requests_total[5m]) > 0.01`.
4. **Cache hit rate collapse**: `rate(tracerag_cache_hits_total[15m]) / (rate(tracerag_cache_hits_total[15m]) + rate(tracerag_cache_misses_total[15m])) < 0.1`.
5. **Ingest failures**: `increase(tracerag_jobs_total{type="ingest",status="failed"}[30m]) > 0`.
