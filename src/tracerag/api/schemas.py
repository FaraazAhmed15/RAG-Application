"""Pydantic request/response models for the API (strict: unknown fields rejected)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr

STAGES = ("embed", "vector", "bm25", "fuse", "rerank", "llm")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QueryRequest(StrictModel):
    question: StrictStr = Field(min_length=1, max_length=2000)
    top_k: StrictInt = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    rerank: StrictBool = True


class Citation(StrictModel):
    chunk_id: str
    doc: str
    snippet: str
    score: float


class QueryResponse(StrictModel):
    query_id: str
    answer: str
    abstained: bool
    abstain_reason: str | None = None
    citations: list[Citation]
    latency_ms: dict[str, float]
    index_version: str


class HealthResponse(StrictModel):
    status: str
    index_version: str
    chunks: int
    embedding_model: str
    rerank_model: str
    llm_model: str


class ErrorBody(StrictModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(StrictModel):
    error: ErrorBody


class IngestAccepted(StrictModel):
    job_id: str
    status: str = "queued"


class JobStatusResponse(StrictModel):
    job_id: str
    type: str
    status: Literal["queued", "running", "succeeded", "failed"]
    progress: float
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    result: dict[str, object] | None = None
    error: str | None = None


class EvalConfigBody(StrictModel):
    chunk_size: StrictInt = Field(default=512, ge=64, le=4096)
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    rerank: StrictBool = True
    ef_search: StrictInt = Field(default=50, ge=8, le=512)


class EvalRunRequest(StrictModel):
    config: EvalConfigBody = EvalConfigBody()
    split: Literal["dev", "test"] = "dev"
    confirm: StrictBool = False  # required True when split="test"


class EvalAccepted(StrictModel):
    job_id: str
    status: str = "queued"


class EvalRunResponse(StrictModel):
    run_id: str
    split: str
    config: dict[str, object]
    index_version: str
    timestamp: str
    aggregates: dict[str, object]
    per_type: dict[str, dict[str, float]]
