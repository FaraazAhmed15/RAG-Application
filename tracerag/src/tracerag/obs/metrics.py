"""Prometheus metrics (Phase 5C). Bounded label values ONLY.

Labels never include question text, query ids or user ids: every label value
comes from a fixed enum (endpoint template, status code, stage name, abstain
reason, job type/status, index_version, llm model). One module-level registry;
`reset()` exists for tests only.
"""

from typing import Any

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

REGISTRY = CollectorRegistry()

REQUESTS = Counter(
    "tracerag_requests_total",
    "Requests by endpoint and status",
    ["endpoint", "status"],
    registry=REGISTRY,
)
LATENCY = Histogram(
    "tracerag_request_latency_seconds",
    "Request latency",
    ["endpoint"],
    registry=REGISTRY,
)
STAGE = Histogram(
    "tracerag_stage_latency_seconds",
    "Pipeline stage latency",
    ["stage"],
    registry=REGISTRY,
)
CACHE_HITS = Counter("tracerag_cache_hits_total", "LRU cache hits", registry=REGISTRY)
CACHE_MISSES = Counter("tracerag_cache_misses_total", "LRU cache misses", registry=REGISTRY)
ABSTAIN = Counter(
    "tracerag_abstain_total",
    "Abstained queries by reason",
    ["reason"],
    registry=REGISTRY,
)
LLM_TOKENS = Counter(
    "tracerag_llm_tokens_total",
    "LLM tokens",
    ["direction"],
    registry=REGISTRY,
)
LLM_COST = Counter("tracerag_llm_cost_total", "LLM cost in USD", registry=REGISTRY)
LLM_ERRORS = Counter("tracerag_llm_errors_total", "LLM errors/retries exhausted", registry=REGISTRY)
JOBS = Counter(
    "tracerag_jobs_total",
    "Background jobs by type and final status",
    ["type", "status"],
    registry=REGISTRY,
)
INDEX_CHUNKS = Gauge(
    "tracerag_index_chunks",
    "Chunks in the live index",
    ["index_version"],
    registry=REGISTRY,
)
SHARD_FAILURES = Counter(
    "tracerag_shard_failures_total",
    "Shard failures (timeout or error) by shard id",
    ["shard"],
    registry=REGISTRY,
)

_STAGES = ("embed", "vector", "bm25", "fuse", "rerank", "llm")


def record_request(endpoint: str, status: int, latency_s: float) -> None:
    REQUESTS.labels(endpoint=endpoint, status=str(status)).inc()
    LATENCY.labels(endpoint=endpoint).observe(latency_s)


def record_stage(name: str, latency_ms: float) -> None:
    if name in _STAGES:
        STAGE.labels(stage=name).observe(max(latency_ms, 0.0) / 1000.0)


def record_cache(hit: bool) -> None:
    (CACHE_HITS if hit else CACHE_MISSES).inc()


def record_abstain(reason: str) -> None:
    ABSTAIN.labels(reason=reason).inc()


def record_llm(tokens_in: int, tokens_out: int, cost: float) -> None:
    if tokens_in:
        LLM_TOKENS.labels(direction="in").inc(tokens_in)
    if tokens_out:
        LLM_TOKENS.labels(direction="out").inc(tokens_out)
    if cost:
        LLM_COST.inc(cost)


def record_llm_error() -> None:
    LLM_ERRORS.inc()


def record_job(job_type: str, status: str) -> None:
    JOBS.labels(type=job_type, status=status).inc()


def record_shard_failure(shard_id: str) -> None:
    SHARD_FAILURES.labels(shard=shard_id).inc()


def set_index(index_version: str, chunks: int) -> None:
    INDEX_CHUNKS.labels(index_version=index_version).set(chunks)


def record_trace(trace: Any) -> None:
    """Wire the pipeline trace into metrics (called once per answer())."""
    for name, ms in trace.stages.items():
        record_stage(name, ms)
    record_cache(bool(trace.cache_hit))
    if trace.abstain_reason:
        record_abstain(trace.abstain_reason)
    if not trace.cache_hit:  # cached traces replay stored tokens; count once only
        record_llm(getattr(trace, "prompt_tokens", 0), getattr(trace, "tokens_out", 0), trace.cost)


def reset() -> None:
    """Test helper: clear all labelsets (unlabeled metrics have none)."""
    for m in (
        REQUESTS,
        LATENCY,
        STAGE,
        CACHE_HITS,
        CACHE_MISSES,
        ABSTAIN,
        LLM_TOKENS,
        LLM_COST,
        LLM_ERRORS,
        JOBS,
        INDEX_CHUNKS,
        SHARD_FAILURES,
    ):
        if getattr(m, "_metrics", None):
            m._metrics.clear()
        elif hasattr(m, "_value"):
            m._value.set(0.0)  # unlabeled metric: reset its single value


def render() -> tuple[str, str]:
    return generate_latest(REGISTRY).decode(), "text/plain; version=0.0.4; charset=utf-8"
