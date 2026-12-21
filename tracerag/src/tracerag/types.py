"""Core data types for TraceRAG."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    id: str
    source: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    start: int
    end: int
    section: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    query_id: str
    stages: dict[str, float]  # stage name -> latency in ms
    retrieved_ids: list[str]
    reranked_ids: list[str]
    answer: str
    citations: list[str]
    cost: float
    latency_ms: float = 0.0
    tokens_out: int = 0  # Phase 5A: LLM output tokens, recorded in the traces table
    # --- Phase 3C: stable fields required by the Phase 4 eval code ---
    vector_ranks: dict[str, int] = field(default_factory=dict)  # chunk id -> rank (1-based)
    bm25_ranks: dict[str, int] = field(default_factory=dict)
    rerank_scores: dict[str, float] = field(default_factory=dict)  # chunk id -> score
    prompt_tokens: int = 0
    abstain_reason: str | None = None
    cache_hit: bool = False
    index_version: str = ""
    mode: str = "hybrid"
    output_flag: str | None = None


@dataclass
class LLMResult:
    text: str
    tokens_in: int
    tokens_out: int
    cost: float
    latency_ms: float = 0.0
