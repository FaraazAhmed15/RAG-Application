"""FastAPI app core (Phase 5A/5B). Factory + lifespan + middleware + endpoints.

- create_app(settings, overrides): lifespan loads the IndexBundle and builds the
  RAGPipeline ONCE at startup; a manifest/embedding-model mismatch fails startup fast.
  Phase 5B: a single background worker runs ingest/eval jobs; ingest swaps the live
  pipeline by reference (staging bundle -> os.replace -> swap_pipeline).
- All endpoints are plain `def` (run in the threadpool), never async.
- overrides: optional dict with prebuilt "store" / "pipeline" / "llm" / "embedder" /
  "reranker" components (tests inject fakes without touching disk paths).
"""

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, cast

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from tracerag.api import jobs
from tracerag.api.deps import (
    AllowAllLimiter,
    TokenBucketLimiter,
    require_api_key,
    require_rate_limit,
)
from tracerag.api.schemas import (
    STAGES,
    Citation,
    EvalAccepted,
    EvalRunRequest,
    EvalRunResponse,
    HealthResponse,
    IngestAccepted,
    JobStatusResponse,
    QueryRequest,
    QueryResponse,
)
from tracerag.config import Settings, get_settings
from tracerag.generation.guardrails import redact_pii
from tracerag.ingest.store import Store
from tracerag.obs import metrics
from tracerag.obs.logging import setup_logging
from tracerag.pipeline import RAGResult

logger = logging.getLogger("tracerag.api")


def create_app(settings: Settings, overrides: dict[str, Any] | None = None) -> FastAPI:
    over = dict(overrides or {})

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        import threading

        store: Store = over.get("store") or Store(settings.db_path)
        app.state.swap_lock = threading.Lock()
        if "pipeline" in over:
            app.state.pipeline = over["pipeline"]
            app.state.index_version = over.get("index_version", "")
            app.state.chunks_by_id = over.get("chunks_by_id", {})
            app.state.components = over.get("components", {})
        else:
            components, pipeline, by_id, version = jobs.assemble_pipeline(
                settings, settings.index_dir, store, over
            )
            app.state.pipeline = pipeline
            app.state.index_version = version
            app.state.chunks_by_id = by_id
            app.state.components = components
        app.state.settings = settings
        app.state.store = store
        if settings.benchmark_mode and "limiter" not in over:
            logger.warning(
                "!!! BENCHMARK MODE: per-key rate limiting is DISABLED (auth stays on). "
                "This exists ONLY for load tests. Never set TRACERAG_BENCHMARK_MODE "
                "in production. !!!"
            )
        app.state.limiter = over.get("limiter") or (
            AllowAllLimiter()
            if settings.benchmark_mode
            else TokenBucketLimiter(settings.api_rate_rpm, settings.api_rate_burst)
        )
        jobstore = jobs.JobStore(settings.db_path)
        recovered = jobstore.recover()
        manager = jobs.JobManager(jobstore)
        manager.start()
        app.state.jobs = manager
        logger.info(
            "startup: index_version=%s chunks=%d recovered_jobs=%d",
            app.state.index_version,
            store.count(),
            recovered,
        )
        yield
        manager.stop()
        store.close()

    app = FastAPI(title="TraceRAG", version="0.1.0", lifespan=lifespan)
    setup_logging(settings)
    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"]
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next: Any) -> Any:
        # request id + body size limit + structured access log
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = rid
        # body size limit (multipart /ingest has its own streaming limit instead)
        if request.method == "POST" and request.url.path != "/ingest":
            try:
                length = int(request.headers.get("content-length", "0"))
            except ValueError:
                length = 0
            if length > settings.max_body_bytes:
                return _error_response(
                    request, 400, "invalid_input", f"body exceeds {settings.max_body_bytes} bytes"
                )
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("unhandled error request_id=%s", rid)
            response = _error_response(request, 500, "internal", "unexpected server error")
        response.headers["X-Request-ID"] = rid
        # bounded labels: use the matched route template, never the raw path
        endpoint = getattr(request.scope.get("route"), "path", request.url.path)
        metrics.record_request(endpoint, response.status_code, time.perf_counter() - started)
        logger.info(
            json.dumps(
                {
                    "request_id": rid,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                }
            )
        )
        return response

    def _error_response(request: Request, status: int, code: str, message: str) -> JSONResponse:
        rid = getattr(request.state, "request_id", "") if hasattr(request, "state") else ""
        return JSONResponse(
            status_code=status,
            content={"error": {"code": code, "message": message, "request_id": rid}},
        )

    @app.exception_handler(RequestValidationError)
    async def on_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", []))
        return _error_response(
            request, 400, "invalid_input", f"{loc}: {first.get('msg', 'invalid input')}"
        )

    @app.exception_handler(HTTPException)
    async def on_http(request: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail
        if isinstance(detail, dict):
            code, message = str(detail.get("code")), str(detail.get("message"))
        else:
            code = {401: "unauthorized", 404: "not_found", 503: "llm_unavailable"}.get(
                exc.status_code, "internal"
            )
            message = str(detail)
        return _error_response(request, exc.status_code, code, message)

    @app.exception_handler(Exception)
    async def on_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error request_id=%s", getattr(request.state, "request_id", ""))
        return _error_response(request, 500, "internal", "unexpected server error")

    @app.post("/query", response_model=QueryResponse, dependencies=[Depends(require_rate_limit)])
    def query(body: QueryRequest, request: Request) -> QueryResponse:
        started = time.perf_counter()
        result: RAGResult = request.app.state.pipeline.answer(
            body.question, mode=body.mode, top_k=body.top_k, rerank=body.rerank
        )
        trace = result.trace
        if trace.abstain_reason == "llm_unavailable":
            raise HTTPException(
                status_code=503,
                detail={"code": "llm_unavailable", "message": "LLM unavailable after retries"},
            )
        by_id = request.app.state.chunks_by_id
        citations = [
            Citation(
                chunk_id=cid,
                doc=by_id[cid].doc_id if cid in by_id else "",
                snippet=by_id[cid].text[:160] if cid in by_id else "",
                score=trace.rerank_scores.get(cid, 0.0),
            )
            for cid in result.citations
        ]
        total_ms = (time.perf_counter() - started) * 1000
        store: Store = request.app.state.store
        store.add_trace(
            {
                "query_id": trace.query_id,
                "created_at": datetime.now(UTC).isoformat(),
                "api_key_id": getattr(request.state, "api_key_id", None),
                "question_redacted": redact_pii(body.question),
                "answer_redacted": redact_pii(result.answer),
                "abstained": result.abstained,
                "abstain_reason": trace.abstain_reason,
                "cache_hit": trace.cache_hit,
                "total_latency_ms": total_ms,
                "stage_latencies": {k: v for k, v in trace.stages.items() if k in STAGES},
                "retrieved": trace.retrieved_ids,
                "reranked": trace.reranked_ids,
                "tokens_in": trace.prompt_tokens,
                "tokens_out": trace.tokens_out,
                "cost": trace.cost,
                "index_version": trace.index_version,
                "error": None,
            }
        )
        return QueryResponse(
            query_id=trace.query_id,
            answer=result.answer,
            abstained=result.abstained,
            abstain_reason=trace.abstain_reason,
            citations=citations,
            latency_ms={k: v for k, v in trace.stages.items() if k in STAGES},
            index_version=trace.index_version,
        )

    @app.get("/trace/{query_id}")
    def get_trace(
        query_id: str, request: Request, _key_id: str = Depends(require_api_key)
    ) -> dict[str, Any]:
        row: dict[str, Any] | None = request.app.state.store.get_trace(query_id)
        if row is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "not_found", "message": f"trace {query_id!r} not found"},
            )
        return row

    @app.post(
        "/ingest",
        status_code=202,
        response_model=IngestAccepted,
        dependencies=[Depends(require_rate_limit)],
    )
    def ingest(
        request: Request,
        file: Annotated[UploadFile | None, File()] = None,
        path: Annotated[str | None, Form()] = None,
    ) -> IngestAccepted:
        """Multipart upload OR an allowlisted server-side path. Never arbitrary paths."""
        settings_ = settings
        allowed_ext = {
            e.strip().lower() for e in settings_.allowed_extensions.split(",") if e.strip()
        }
        source: Path | None = None
        if file is not None and file.filename:
            ext = Path(file.filename).suffix.lower()
            if ext not in allowed_ext:
                raise HTTPException(
                    status_code=400,
                    detail={"code": "invalid_input", "message": f"file type {ext!r} not allowed"},
                )
            upload_dir = Path(settings_.upload_dir)
            upload_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = upload_dir / f"{uuid.uuid4().hex}{ext}"
            size = 0
            with open(tmp_path, "wb") as out:
                while True:
                    chunk = file.file.read(1 << 20)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > settings_.max_upload_bytes:
                        out.close()
                        tmp_path.unlink(missing_ok=True)
                        raise HTTPException(
                            status_code=400,
                            detail={
                                "code": "invalid_input",
                                "message": f"upload exceeds {settings_.max_upload_bytes} bytes",
                            },
                        )
                    out.write(chunk)
            source = tmp_path
        elif path:
            resolved = Path(path).resolve()
            allow_root = Path(settings_.ingest_allow_dir).resolve()
            if allow_root not in resolved.parents and resolved != allow_root:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "code": "invalid_input",
                        "message": "path outside the allowlisted ingest directory",
                    },
                )
            if not resolved.is_file():
                raise HTTPException(
                    status_code=400,
                    detail={"code": "invalid_input", "message": f"path {path!r} is not a file"},
                )
            if resolved.suffix.lower() not in allowed_ext:
                raise HTTPException(
                    status_code=400,
                    detail={"code": "invalid_input", "message": "file type not allowed"},
                )
            source = resolved
        else:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_input", "message": "provide a file upload or a path"},
            )
        assert source is not None
        app = request.app
        job_id = app.state.jobs.enqueue(
            "ingest",
            lambda _jid, progress, _src=source: jobs.run_ingest_job(
                settings, app.state.store, app.state.components, app, _src, progress
            ),
        )
        return IngestAccepted(job_id=job_id)

    @app.get(
        "/ingest/{job_id}",
        response_model=JobStatusResponse,
        dependencies=[Depends(require_api_key)],
    )
    def ingest_status(job_id: str, request: Request) -> JobStatusResponse:
        row = request.app.state.jobs.store.get(job_id)
        if row is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "not_found", "message": f"job {job_id!r} not found"},
            )
        return JobStatusResponse(
            job_id=row["job_id"],
            type=row["type"],
            status=row["status"],
            progress=row["progress"] or 0.0,
            created_at=row.get("created_at"),
            started_at=row.get("started_at"),
            finished_at=row.get("finished_at"),
            result=row.get("result"),
            error=row.get("error"),
        )

    @app.post(
        "/eval/run",
        status_code=202,
        response_model=EvalAccepted,
        dependencies=[Depends(require_rate_limit)],
    )
    def eval_run(body: EvalRunRequest, request: Request) -> EvalAccepted:
        if body.split == "test" and not body.confirm:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "invalid_input",
                    "message": "split=test requires confirm=true in the request body",
                },
            )
        app = request.app
        config_data = body.config.model_dump()
        job_id = app.state.jobs.enqueue(
            "eval",
            lambda _jid, progress: jobs.run_eval_job(
                settings, app.state.store, app.state.components, config_data, body.split, progress
            ),
        )
        return EvalAccepted(job_id=job_id)

    @app.get(
        "/eval/{run_id}", response_model=EvalRunResponse, dependencies=[Depends(require_api_key)]
    )
    def eval_get(run_id: str, request: Request) -> EvalRunResponse:
        from tracerag.eval.runner import RunStore

        run = RunStore(settings.db_path).get_run(run_id)
        if run is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "not_found", "message": f"eval run {run_id!r} not found"},
            )
        items: list[dict[str, Any]] = cast("list[dict[str, Any]]", run["items"])
        per_type: dict[str, dict[str, float]] = {}
        for it in items:
            g = per_type.setdefault(it["question_type"], {"n": 0.0, "recall@10": 0.0})
            g["n"] += 1
            g["recall@10"] += float(it["metrics"].get("recall@10", 0.0))
        for g in per_type.values():
            if g["n"]:
                g["recall@10"] = g["recall@10"] / g["n"]
        return EvalRunResponse(
            run_id=str(run["run_id"]),
            split=str(run["split"]),
            config=cast("dict[str, object]", run["config"]),
            index_version=str(run["index_version"]),
            timestamp=str(run["timestamp"]),
            aggregates=cast("dict[str, object]", run["aggregates"]),
            per_type=per_type,
        )

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        store: Store = request.app.state.store
        metrics.set_index(request.app.state.index_version, store.count())
        return HealthResponse(
            status="ok",
            index_version=request.app.state.index_version,
            chunks=store.count(),
            embedding_model=settings.embedding_model,
            rerank_model=settings.rerank_model,
            llm_model=settings.llm_name,
        )

    @app.get("/metrics", dependencies=[] if settings.metrics_public else [Depends(require_api_key)])
    def metrics_endpoint() -> PlainTextResponse:
        body, media = metrics.render()
        return PlainTextResponse(body, media_type=media)

    return app


# Module-level ASGI app: the target of `uvicorn tracerag.api.main:app`
# (docker/entrypoint.sh and benchmarks/load/run_matrix.py). Importing this
# module only builds the app shell; the index/store load in the lifespan
# runs at server startup, not at import.
app = create_app(get_settings())
