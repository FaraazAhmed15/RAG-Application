"""Phase 5A tests: FastAPI app core (fakes only, no network)."""

import hashlib
import json
import logging

import pytest
from fastapi.testclient import TestClient

from tracerag.api.main import create_app
from tracerag.config import Settings
from tracerag.generation.llm import FakeLLM
from tracerag.index.bm25 import BM25Index
from tracerag.index.brute import BruteForceIndex
from tracerag.index.embedder import FakeEmbedder
from tracerag.index.persist import IndexBundle
from tracerag.ingest.store import Store
from tracerag.types import Chunk, Document

TEXTS = [
    "Paris is the capital of France.",
    "Berlin is the capital of Germany.",
    "The fox runs fast in the forest.",
    "Dogs are loyal animals.",
    "Rome was the center of an empire.",
    "Tokyo is a huge city in Japan.",
]
CHUNKS = [
    Chunk(
        id=f"doc-a-{i}",
        doc_id="doc-a",
        text=t,
        start=0,
        end=len(t),
        section="s",
        meta={"source": "f.md", "content_hash": f"h{i}"},
    )
    for i, t in enumerate(TEXTS)
]


def _vid(chunk_id: str) -> int:
    return int(hashlib.sha256(chunk_id.encode()).hexdigest()[:15], 16)


def _make_settings(tmp, **kw) -> Settings:
    base = dict(
        use_fakes=True,
        api_keys="key-one,key-two",
        api_rate_rpm=1000000.0,
        api_rate_burst=100,
        max_body_bytes=100000,
        db_path=str(tmp / "app.db"),
        index_dir=str(tmp / "index"),
        min_evidence_score=0.5,
    )
    base.update(kw)
    return Settings(**base)


def _make_store(path: str) -> Store:
    store = Store(path)
    doc = Document(id="doc-a", source="f.md", text=" ".join(TEXTS))
    store.add_document(doc, content_hash="dochash")
    store.add_chunks(CHUNKS)
    return store


def _make_bundle(settings: Settings, model: str | None = None) -> str:
    emb = FakeEmbedder(dim=8)
    vi = BruteForceIndex()
    vi.add([_vid(c.id) for c in CHUNKS], emb.embed(TEXTS))
    bm = BM25Index()
    bm.add([_vid(c.id) for c in CHUNKS], TEXTS)
    return IndexBundle.save(
        settings.index_dir,
        vector_index=vi,
        keyword_index=bm,
        embedding_model=model or settings.embedding_model,
    )


def make_client(tmp, llm=None, **settings_kw):
    settings = _make_settings(tmp, **settings_kw)
    _make_bundle(settings)
    _make_store(settings.db_path)
    overrides = {"llm": llm} if llm else None
    app = create_app(settings, overrides=overrides)
    return TestClient(app), settings


AUTH = {"X-API-Key": "key-one"}
HAPPY_LLM = FakeLLM(outputs=["Paris is the capital of France [1]."])


def _query(client, **kw):
    body = {"question": "What is the capital of France?", **kw}
    return client.post("/query", json=body, headers=AUTH)


class TestHappyPath:
    def test_query_returns_api_contract(self, tmp_path) -> None:
        client, _s = make_client(tmp_path, llm=HAPPY_LLM)
        with client:
            r = _query(client, top_k=3)
        assert r.status_code == 200
        d = r.json()
        assert d["query_id"] and d["answer"].startswith("Paris")
        assert d["abstained"] is False and d["abstain_reason"] is None
        assert d["citations"][0]["chunk_id"] == "doc-a-0"
        assert d["citations"][0]["doc"] == "doc-a"
        assert d["citations"][0]["snippet"]
        assert d["citations"][0]["score"] >= 0.0
        for stage in ("embed", "vector", "bm25", "fuse", "rerank", "llm"):
            assert stage in d["latency_ms"]
        assert d["index_version"]
        assert "X-Request-ID" in r.headers

    def test_health_public_no_auth(self, tmp_path) -> None:
        client, _s = make_client(tmp_path)
        with client:
            r = client.get("/health")
        assert r.status_code == 200
        d = r.json()
        assert d["status"] == "ok"
        assert d["chunks"] == 6
        assert d["index_version"]
        assert "embedding_model" in d and "llm_model" in d

    def test_trace_endpoint_returns_stored_row(self, tmp_path) -> None:
        client, _s = make_client(tmp_path, llm=HAPPY_LLM)
        with client:
            qid = _query(client).json()["query_id"]
            r = client.get(f"/trace/{qid}", headers=AUTH)
        assert r.status_code == 200
        d = r.json()
        assert d["query_id"] == qid
        assert d["abstained"] is False
        assert d["cache_hit"] is False
        assert isinstance(d["retrieved"], list)
        assert d["total_latency_ms"] >= 0.0
        assert d["index_version"]
        assert d["error"] is None

    def test_trace_unknown_id_404(self, tmp_path) -> None:
        client, _s = make_client(tmp_path)
        with client:
            r = client.get("/trace/deadbeef", headers=AUTH)
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "not_found"


class TestValidation:
    def test_unknown_field_rejected(self, tmp_path) -> None:
        client, _s = make_client(tmp_path)
        with client:
            r = _query(client, evil="x")
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "invalid_input"

    @pytest.mark.parametrize(
        "body",
        [
            {"question": ""},
            {"question": "x" * 2001},
            {"question": "ok", "top_k": 0},
            {"question": "ok", "top_k": 21},
            {"question": "ok", "mode": "quantum"},
            {"question": "ok", "rerank": "yes"},
            {},
        ],
    )
    def test_invalid_bodies_400(self, tmp_path, body) -> None:
        client, _s = make_client(tmp_path)
        with client:
            r = client.post("/query", json=body, headers=AUTH)
        assert r.status_code == 400
        e = r.json()["error"]
        assert e["code"] == "invalid_input" and e["request_id"]


class TestAuth:
    def test_missing_key_401(self, tmp_path) -> None:
        client, _s = make_client(tmp_path)
        with client:
            r = client.post("/query", json={"question": "q"})
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "unauthorized"

    def test_wrong_key_401(self, tmp_path) -> None:
        client, _s = make_client(tmp_path)
        with client:
            r = client.post("/query", json={"question": "q"}, headers={"X-API-Key": "nope"})
        assert r.status_code == 401

    def test_second_valid_key_accepted(self, tmp_path) -> None:
        client, _s = make_client(tmp_path, llm=HAPPY_LLM)
        with client:
            r = client.post(
                "/query",
                json={"question": "capital of France?"},
                headers={"X-API-Key": "key-two"},
            )
        assert r.status_code == 200


class TestRateLimit:
    def test_second_request_429(self, tmp_path) -> None:
        client, _s = make_client(tmp_path, llm=HAPPY_LLM, api_rate_burst=1, api_rate_rpm=1.0)
        with client:
            assert _query(client).status_code == 200
            r = _query(client, question="different question about Berlin?")
        assert r.status_code == 429
        assert r.json()["error"]["code"] == "rate_limited"


class TestRequestId:
    def test_echoed_and_generated(self, tmp_path) -> None:
        client, _s = make_client(tmp_path)
        with client:
            r = client.get("/health", headers={"X-Request-ID": "req-123"})
            assert r.headers["X-Request-ID"] == "req-123"
            r2 = client.get("/health")
            assert r2.headers["X-Request-ID"] and r2.headers["X-Request-ID"] != "req-123"

    def test_error_body_carries_request_id(self, tmp_path) -> None:
        client, _s = make_client(tmp_path)
        with client:
            r = client.get("/trace/none", headers={**AUTH, "X-Request-ID": "rid-9"})
        assert r.json()["error"]["request_id"] == "rid-9"


class TestAbstain:
    def test_abstain_response_shape(self, tmp_path) -> None:
        client, _s = make_client(tmp_path, llm=FakeLLM(outputs=["x"]), min_evidence_score=999.0)
        with client:
            r = _query(client)
        assert r.status_code == 200
        d = r.json()
        assert d["abstained"] is True
        assert d["answer"] == ""
        assert d["citations"] == []
        assert d["abstain_reason"] == "low_retrieval_confidence"


class TestLLMDown:
    def test_llm_unavailable_maps_to_503(self, tmp_path) -> None:
        client, _s = make_client(
            tmp_path, llm=FakeLLM(outputs=["x"], errors=[TimeoutError("down")])
        )
        with client:
            r = _query(client)
        assert r.status_code == 503
        e = r.json()["error"]
        assert e["code"] == "llm_unavailable" and e["request_id"]


class TestTracePersistence:
    def test_redaction_in_stored_rows(self, tmp_path) -> None:
        llm = FakeLLM(outputs=["contact bob@corp.com today [1]."])
        client, _s = make_client(tmp_path, llm=llm)
        with client:
            qid = _query(client, question="email bob@corp.com who is in charge?").json()["query_id"]
            row = client.get(f"/trace/{qid}", headers=AUTH).json()
        assert "bob@corp.com" not in row["question_redacted"]
        assert "bob@corp.com" not in row["answer_redacted"]
        assert row["tokens_in"] > 0 and row["tokens_out"] > 0
        assert row["api_key_id"] and len(row["api_key_id"]) == 8
        assert "key-one" not in json.dumps(row)

    def test_tokens_out_recorded(self, tmp_path) -> None:
        llm = FakeLLM(outputs=["answer [1]"], tokens_in=50, tokens_out=7)
        client, _s = make_client(tmp_path, llm=llm)
        with client:
            qid = _query(client).json()["query_id"]
            row = client.get(f"/trace/{qid}", headers=AUTH).json()
        assert row["tokens_out"] == 7 and row["tokens_in"] > 0


class TestStartupFailFast:
    def test_index_model_mismatch_fails_startup(self, tmp_path) -> None:
        settings = _make_settings(tmp_path)
        _make_bundle(settings, model="some-other-model")
        _make_store(settings.db_path)
        app = create_app(settings)
        with pytest.raises(RuntimeError, match="embedding model"), TestClient(app):
            pass


class TestLogs:
    def test_no_secrets_in_logs_request_id_present(self, tmp_path, caplog) -> None:
        client, _s = make_client(tmp_path, llm=HAPPY_LLM)
        with caplog.at_level(logging.INFO, logger="tracerag.api"), client:
            r = _query(client)
        blob = caplog.text
        assert "key-one" not in blob and "key-two" not in blob
        assert r.headers["X-Request-ID"] in blob  # every request logged with its id


class TestBenchmarkMode:
    """Phase 6D: benchmark_mode disables ONLY the per-key rate limit."""

    def test_rate_limit_still_applies_by_default(self, tmp_path) -> None:
        # burst=1 + ~zero refill: second immediate request is 429
        client, _s = make_client(tmp_path, llm=HAPPY_LLM, api_rate_rpm=0.06, api_rate_burst=1)
        with client:
            assert _query(client).status_code == 200
            assert _query(client).status_code == 429

    def test_benchmark_mode_bypasses_rate_limit(self, tmp_path) -> None:
        client, _s = make_client(
            tmp_path,
            llm=HAPPY_LLM,
            api_rate_rpm=0.06,
            api_rate_burst=1,
            benchmark_mode=True,
        )
        with client:
            assert _query(client).status_code == 200
            assert _query(client).status_code == 200  # limiter bypassed

    def test_benchmark_mode_warns_loudly(self, tmp_path, caplog) -> None:
        client, _s = make_client(tmp_path, llm=HAPPY_LLM, benchmark_mode=True)
        with caplog.at_level(logging.WARNING, logger="tracerag.api"), client:
            _query(client)
        assert "BENCHMARK MODE" in caplog.text
