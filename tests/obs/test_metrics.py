"""Phase 5C tests: metrics counters, /metrics endpoint, bounded label cardinality."""

from contextlib import contextmanager

import pytest
from prometheus_client.parser import text_string_to_metric_families

from tests.api.test_main import make_client
from tracerag.obs import metrics

QUERY = {"question": "What is the capital of France?"}
AUTH = {"X-API-Key": "key-one"}


@pytest.fixture(autouse=True)
def _reset():
    metrics.reset()
    yield
    metrics.reset()


@contextmanager
def client_ctx(tmp, **kw):
    client, settings = make_client(tmp, **kw)
    with client:
        yield client


def _requests_count(endpoint="/query", status="200"):
    return metrics.REGISTRY.get_sample_value(
        "tracerag_requests_total", {"endpoint": endpoint, "status": status}
    )


def test_metrics_increment_after_query(tmp):
    with client_ctx(tmp) as client:
        before = _requests_count()
        r = client.post("/query", json=QUERY, headers=AUTH)
        assert r.status_code == 200
        assert _requests_count() - (before or 0) == 1
        assert metrics.REGISTRY.get_sample_value("tracerag_cache_misses_total") == 1
        assert metrics.REGISTRY.get_sample_value("tracerag_llm_tokens_total", {"direction": "out"})
        assert _requests_count("/health") is None or _requests_count("/health") == 0


def test_cache_hit_and_abstain_counters(tmp):
    with client_ctx(tmp, min_evidence_score=999.0) as client:
        client.post("/query", json=QUERY, headers=AUTH)
        assert (
            metrics.REGISTRY.get_sample_value(
                "tracerag_abstain_total", {"reason": "low_retrieval_confidence"}
            )
            == 1
        )
        # abstained results are cached -> next call is a cache hit
        client.post("/query", json=QUERY, headers=AUTH)
        assert metrics.REGISTRY.get_sample_value("tracerag_cache_hits_total") == 1


def test_stage_histograms_labeled(tmp):
    with client_ctx(tmp) as client:
        client.post("/query", json=QUERY, headers=AUTH)
        out = client.get("/metrics", headers=AUTH).text
    names = {f.name for f in text_string_to_metric_families(out)}
    assert "tracerag_stage_latency_seconds" in names


def test_label_cardinality_bounded_across_100_questions(tmp):
    with client_ctx(tmp) as client:
        for i in range(100):
            q = {"question": f"unique question number {i} about topic {i * 7}"}
            r = client.post("/query", json=q, headers=AUTH)
            assert r.status_code == 200
        out = client.get("/metrics", headers=AUTH).text
    for fam in text_string_to_metric_families(out):
        for s in fam.samples:
            for v in s.labels.values():
                assert "unique question" not in v
    stage = metrics.REGISTRY.get_sample_value(
        "tracerag_stage_latency_seconds_count", {"stage": "embed"}
    )
    assert stage == 100


def test_metrics_output_parses(tmp):
    with client_ctx(tmp) as client:
        out = client.get("/metrics", headers=AUTH).text
    fams = list(text_string_to_metric_families(out))
    assert len(fams) > 0
    assert any(f.name.startswith("tracerag_requests") for f in fams)


def test_metrics_auth_required_by_default(tmp):
    with client_ctx(tmp) as client:
        assert client.get("/metrics").status_code == 401


def test_metrics_public_when_enabled(tmp):
    with client_ctx(tmp, metrics_public=True) as client:
        r = client.get("/metrics")
    assert r.status_code == 200
    assert "tracerag_requests_total" in r.text or "tracerag_requests" in r.text


def test_metrics_index_gauges(tmp):
    with client_ctx(tmp) as client:
        client.get("/health")
        out = client.get("/metrics", headers=AUTH).text
    assert "tracerag_index_chunks" in out


def test_job_status_counters(tmp):
    with client_ctx(tmp) as client:
        r = client.post(
            "/eval/run",
            json={"config": {"mode": "hybrid"}, "split": "dev"},
            headers=AUTH,
        )
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        status = "queued"
        for _ in range(200):
            row = client.get(f"/ingest/{job_id}", headers=AUTH).json()
            status = row["status"]
            if status in ("succeeded", "failed"):
                break
    assert (
        metrics.REGISTRY.get_sample_value("tracerag_jobs_total", {"type": "eval", "status": status})
        == 1
    )


def test_question_text_never_a_metric_label(tmp):
    with client_ctx(tmp) as client:
        r = client.post("/query", json=QUERY, headers=AUTH)
        assert r.status_code == 200
        out = client.get("/metrics", headers=AUTH).text
    assert "capital of France" not in out
