"""Shard server tests (in-process via FastAPI TestClient; no network)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tracerag.config import Settings
from tracerag.index.bm25 import BM25Index
from tracerag.index.brute import BruteForceIndex
from tracerag.index.embedder import FakeEmbedder
from tracerag.shard.server import create_shard_app
from tracerag.shard.shard import ShardService, chunk_vid
from tracerag.types import Chunk

DIM = 16
KEY = "internal-secret"


def make_service() -> tuple[ShardService, list[Chunk]]:
    chunks = [
        Chunk(
            id=f"doc{d}::c0",
            doc_id=f"doc{d}",
            text=f"topic{d} retrieval content",
            start=0,
            end=20,
            section="body",
        )
        for d in range(10)
    ]
    emb = FakeEmbedder(DIM)
    vi, ki = BruteForceIndex(), BM25Index()
    vecs = emb.embed([c.text for c in chunks])
    vi.add([chunk_vid(c.id) for c in chunks], vecs)
    ki.add([chunk_vid(c.id) for c in chunks], [c.text for c in chunks])
    return ShardService(vi, ki), chunks


def make_client(key: str | None) -> TestClient:
    svc, _ = make_service()
    app = create_shard_app(Settings(internal_api_key=KEY), overrides={"service": svc})
    tc = TestClient(app)
    tc.headers.update({"X-Internal-Key": key} if key else {})
    return tc


def test_search_requires_internal_key() -> None:
    body = {
        "query_vec": [0.1] * DIM,
        "query_text": "topic1 retrieval",
        "k": 3,
        "global_stats": None,
    }
    with make_client(None) as tc:
        assert tc.post("/internal/search", json=body).status_code == 401
    with make_client("wrong") as tc:
        assert tc.post("/internal/search", json=body).status_code == 401


def test_search_returns_both_hit_lists() -> None:
    svc = make_service()[0]
    emb = FakeEmbedder(DIM)
    q = "topic1 retrieval"
    qv = [float(x) for x in emb.embed([q])[0]]
    with make_client(KEY) as tc:
        resp = tc.post(
            "/internal/search",
            json={"query_vec": qv, "query_text": q, "k": 3, "global_stats": None},
        )
    assert resp.status_code == 200
    out = resp.json()
    expect_vec, expect_bm = svc.search(emb.embed([q])[0], q, 3)
    assert out["vector_hits"] == [[i, s] for i, s in expect_vec]
    assert out["bm25_hits"] == [[i, s] for i, s in expect_bm]


def test_stats_endpoint_reports_collection_stats() -> None:
    svc = make_service()[0]
    with make_client(KEY) as tc:
        resp = tc.post("/internal/stats", json={"terms": ["topic1", "missing"]})
    assert resp.status_code == 200
    out = resp.json()
    assert out["n"] == 10
    assert out["df"] == {"topic1": 1, "missing": 0}
    assert svc.stats(["topic1"])["df"] == {"topic1": 1}


def test_internal_health() -> None:
    with make_client(KEY) as tc:
        resp = tc.get("/internal/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["n_chunks"] == 10
