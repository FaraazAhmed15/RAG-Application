"""Typed, env-overridable settings for TraceRAG."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class HNSWSettings(BaseSettings):
    m: int = 16
    ef_construction: int = 200
    ef_search: int = 64


class BM25Settings(BaseSettings):
    k1: float = 1.5
    b: float = 0.75


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TRACERAG_", env_nested_delimiter="__", extra="ignore"
    )

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 512
    chunk_overlap: int = 64
    hnsw: HNSWSettings = HNSWSettings()
    bm25: BM25Settings = BM25Settings()
    retrieve_k: int = 50
    rerank_k: int = 5
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    min_evidence_score: float = 0.35
    context_token_budget: int = 2048
    redact_answers: bool = False
    rrf_k: int = 60
    cache_size: int = 128
    llm_name: str = "gpt-4o-mini"
    # --- Phase 5A: API serving ---
    use_fakes: bool = False  # wire FakeEmbedder/FakeReranker/FakeLLM (tests/offline)
    api_keys: str = ""  # comma-separated; env TRACERAG_API_KEYS
    api_rate_rpm: float = 120.0  # token bucket refill per minute per key
    api_rate_burst: int = 30  # token bucket capacity per key
    max_body_bytes: int = 1_000_000
    cors_origins: str = ""  # comma-separated; default: no allowed origins (never "*")
    index_dir: str = "data/index"
    db_path: str = "data/tracerag.db"
    # --- Phase 5B: background jobs ---
    upload_dir: str = "data/uploads"
    ingest_allow_dir: str = "data/uploads"  # only paths under this dir are ingested
    max_upload_bytes: int = 20_000_000
    allowed_extensions: str = ".md,.txt,.html,.pdf"
    golden_path: str = "data/golden.jsonl"
    eval_index_dir: str = "eval_indexes"
    # --- Phase 5C: observability ---
    log_format: str = "json"  # json | text
    log_level: str = "INFO"
    metrics_public: bool = False  # False -> GET /metrics requires X-API-Key
    # --- Phase 6D: load testing (all default OFF/safe) ---
    # Disables ONLY the per-key rate limit (auth stays ON); a loud WARNING is
    # logged at startup. Never enable in production.
    benchmark_mode: bool = False
    # FakeLLM sleeps this many ms per generate() call (0 = no sleep); only used
    # when the fake LLM is active (use_fakes / use_fakes_for_llm_only).
    fake_llm_latency_ms: float = 0.0
    # Real embedder + reranker + index, FAKE LLM (never a paid call). The
    # embedder/reranker weights still load from disk/cache, so the serving path
    # is real except generation.
    use_fakes_for_llm_only: bool = False
    # --- Phase 6E: sharding (default OFF: empty shards = normal local index) ---
    shards: str = ""  # comma-separated shard base URLs; empty = local hybrid
    shard_timeout_s: float = 2.0  # per-shard fan-out timeout (search + stats)
    internal_api_key: str = ""  # shard servers' X-Internal-Key auth (env var)


def get_settings() -> Settings:
    return Settings()
