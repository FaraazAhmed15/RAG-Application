"""Internal shard server (Phase 6E): /internal/search + /internal/stats.

Protected by an internal API key from the environment
(TRACERAG_INTERNAL_API_KEY, checked with a constant-time compare). All
endpoints are plain `def` (threadpool). Run with:
TRACERAG_ROLE=shard uvicorn tracerag.shard.server:app
"""

import hmac
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from tracerag.config import Settings, get_settings

logger = logging.getLogger("tracerag.shard")


class SearchBody(BaseModel):
    query_vec: list[float] | None  # None = BM25-only fan-out
    query_text: str
    k: int
    global_stats: Any | None = None  # GlobalStats dict {"n","avgdl","df"}


class StatsBody(BaseModel):
    terms: list[str]


def _require_internal_key(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    provided = request.headers.get("x-internal-key")
    if (
        not settings.internal_api_key
        or not provided
        or not hmac.compare_digest(provided, settings.internal_api_key)
    ):
        raise HTTPException(
            status_code=401, detail={"code": "unauthorized", "message": "invalid internal key"}
        )
    return settings


def _as_global_stats(raw: Any) -> object | None:
    """Rebuild a GlobalStats from the JSON body (no import cycle here)."""
    if raw is None:
        return None
    from tracerag.index.bm25 import GlobalStats

    return GlobalStats(n=int(raw["n"]), avgdl=float(raw["avgdl"]), df=dict(raw["df"]))


def create_shard_app(settings: Settings, overrides: dict[str, Any] | None = None) -> FastAPI:
    """Shard app. overrides={"service": ShardService} injects a prebuilt
    shard (tests); otherwise the bundle at settings.index_dir is loaded at
    startup exactly like the main API (fail fast on mismatch)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if "service" in (overrides or {}):
            app.state.service = (overrides or {})["service"]
        else:
            from tracerag.api.jobs import _load_vector_cls
            from tracerag.index.persist import IndexBundle

            try:
                vi, ki, _m = IndexBundle.load(
                    settings.index_dir,
                    _load_vector_cls(_manifest_vector_type(settings.index_dir)),
                    settings.embedding_model,
                )
            except (OSError, ValueError, KeyError) as exc:
                raise RuntimeError(
                    f"cannot start shard: index bundle at {settings.index_dir!r}: {exc}"
                ) from exc
            from tracerag.index.bm25 import BM25Index
            from tracerag.shard.shard import ShardService

            app.state.service = ShardService(vi, cast("BM25Index", ki))
        app.state.settings = settings
        n_docs = int(app.state.service.stats([])["n"])
        logger.info("shard startup: n_chunks=%d", n_docs)
        yield

    app = FastAPI(title="TraceRAG shard", version="0.1.0", lifespan=lifespan)

    @app.post("/internal/search")
    def search(body: SearchBody, request: Request) -> dict[str, Any]:
        _require_internal_key(request)
        svc = request.app.state.service
        qv = None if body.query_vec is None else np.asarray(body.query_vec, dtype=np.float32)
        if qv is not None and qv.ndim != 1:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_input", "message": "query_vec must be 1-D"},
            )
        vec_hits, bm_hits = svc.search(
            qv, body.query_text, body.k, global_stats=_as_global_stats(body.global_stats)
        )
        return {
            "vector_hits": [[i, s] for i, s in vec_hits],
            "bm25_hits": [[i, s] for i, s in bm_hits],
        }

    @app.post("/internal/stats")
    def stats(body: StatsBody, request: Request) -> dict[str, Any]:
        _require_internal_key(request)
        out: dict[str, Any] = request.app.state.service.stats(body.terms)
        return out

    @app.get("/internal/health")
    def health(request: Request) -> dict[str, Any]:
        _require_internal_key(request)
        svc = request.app.state.service
        return {"status": "ok", "n_chunks": int(svc.stats([])["n"])}

    return app


def _manifest_vector_type(bundle_base: str) -> str:
    import json

    with open(f"{bundle_base}.manifest.json") as f:
        manifest: dict[str, Any] = json.load(f)
    return str(manifest["vector_type"])


# Module-level ASGI app: `uvicorn tracerag.shard.server:app` (docker/entrypoint.sh).
app = create_shard_app(get_settings())
