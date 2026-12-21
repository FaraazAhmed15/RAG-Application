"""Phase 5D tests: dashboard data-access layer on a small fixture database."""

import json
import sqlite3

import pandas as pd
import pytest

from tracerag.api.jobs import JobStore as _JS
from tracerag.dashboards import data as D
from tracerag.eval.runner import RunStore
from tracerag.ingest.store import Store

T0 = "2026-01-01T10:00:00+00:00"


def _trace(qid: str, at: str, **kw) -> dict:
    base = {
        "query_id": qid,
        "created_at": at,
        "api_key_id": "abcd1234",
        "question_redacted": f"redacted q {qid}",
        "answer_redacted": "redacted answer [1]",
        "abstained": False,
        "abstain_reason": None,
        "cache_hit": False,
        "total_latency_ms": 100.0,
        "stage_latencies": {
            "embed": 5.0,
            "vector": 3.0,
            "bm25": 2.0,
            "fuse": 1.0,
            "rerank": 10.0,
            "llm": 50.0,
        },
        "retrieved": ["c1", "c2"],
        "reranked": ["c1"],
        "tokens_in": 20,
        "tokens_out": 7,
        "cost": 0.01,
        "index_version": "v1",
        "error": None,
    }
    base.update(kw)
    return base


def _item(qid: str, recall: float, label: str, qtype: str = "fact") -> dict:
    return {
        "question_id": qid,
        "question": f"q {qid}",
        "question_type": qtype,
        "answer": "ans [1]",
        "abstained": False,
        "abstain_reason": None,
        "gold_chunk_ids": ["g1"],
        "retrieved_ids": ["g1", "x"],
        "reranked_ids": ["g1"],
        "metrics": {"recall@10": recall, "mrr": recall},
        "verdict": "correct" if label == "PASS" else "wrong",
        "reason": "",
        "faithfulness": 1.0,
        "failure_label": label,
        "evidence": {"gold_ranks": {"g1": 2}},
        "latency_ms": 12.0,
    }


@pytest.fixture
def db(tmp_path) -> str:
    path = str(tmp_path / "dash.db")
    store = Store(path)
    store.add_trace(_trace("q1", "2026-01-01T10:00:00+00:00"))
    store.add_trace(_trace("q2", "2026-01-01T10:30:00+00:00", cache_hit=True))
    store.add_trace(
        _trace(
            "q3",
            "2026-01-02T09:00:00+00:00",
            abstained=True,
            abstain_reason="low_retrieval_confidence",
            error=None,
            cost=0.02,
        )
    )
    store.close()
    jobs = _JS(path)
    from tracerag.api.jobs import JobManager

    mgr = JobManager(jobs)  # no worker thread: only job rows are needed
    j1 = mgr.enqueue("ingest", lambda *_: None)
    jobs.finish(j1, "succeeded", "{}", None)
    j2 = mgr.enqueue("ingest", lambda *_: None)
    jobs.finish(j2, "failed", None, "ValueError: bad file")
    runs = RunStore(path)
    runs.save_run(
        {
            "run_id": "run-a",
            "config_json": json.dumps({"mode": "hybrid"}),
            "config_hash": "h-a",
            "index_version": "v1",
            "git_commit": "deadbeef",
            "split": "dev",
            "timestamp": T0,
            "items": [_item("q1", 1.0, "PASS"), _item("q2", 0.0, "RANKING")],
            "aggregates": {"recall@10": {"mean": 0.5, "ci95_lo": 0.1, "ci95_hi": 0.9, "n": 2}},
        }
    )
    runs.save_run(
        {
            "run_id": "run-b",
            "config_json": json.dumps({"mode": "vector"}),
            "config_hash": "h-b",
            "index_version": "v1",
            "git_commit": "deadbeef",
            "split": "dev",
            "timestamp": "2026-01-03T10:00:00+00:00",
            "items": [_item("q1", 0.5, "PASS"), _item("q2", 0.5, "PASS")],
            "aggregates": {"recall@10": {"mean": 0.5, "ci95_lo": 0.1, "ci95_hi": 0.9, "n": 2}},
        }
    )
    return path


def test_load_traces_dataframe(db):
    df = D.load_traces(db)
    assert len(df) == 3
    assert {"query_id", "cost", "abstained", "cache_hit", "stage_latencies"} <= set(df.columns)
    assert df["cost"].sum() == pytest.approx(0.04)


def test_read_only_open(db):
    """The dashboard connection must be read-only (mode=ro)."""
    conn = D._ro_connect(db)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("INSERT INTO traces (query_id, created_at) VALUES ('x', 'x')")
    conn.close()


def test_missing_db_returns_empty(tmp_path):
    df = D.load_traces(str(tmp_path / "nope.db"))
    assert isinstance(df, pd.DataFrame) and df.empty


def test_queries_over_time(db):
    df = D.load_traces(db)
    by_hour = D.queries_over_time(df)
    assert by_hour["count"].sum() == 3
    assert (by_hour["count"] >= 0).all()


def test_stage_percentiles(db):
    df = D.load_traces(db)
    st = D.stage_percentiles(df)
    assert set(st["stage"]) == {"embed", "vector", "bm25", "fuse", "rerank", "llm"}
    llm = st[st["stage"] == "llm"].iloc[0]
    assert llm["p50"] == pytest.approx(50.0)
    assert llm["p95"] == pytest.approx(50.0)


def test_cache_hit_and_abstain_rates(db):
    df = D.load_traces(db)
    assert D.cache_hit_rate(df) == pytest.approx(1 / 3)
    rate, reasons = D.abstain_summary(df)
    assert rate == pytest.approx(1 / 3)
    assert reasons.iloc[0]["reason"] == "low_retrieval_confidence"
    assert reasons.iloc[0]["count"] == 1


def test_cost_per_day_and_error_rate(db):
    df = D.load_traces(db)
    per_day = D.cost_per_day(df)
    assert per_day[per_day["day"] == "2026-01-01"]["cost"].iloc[0] == pytest.approx(0.02)
    assert D.error_rate(df) == 0.0


def test_load_eval_runs_and_items(db):
    runs = D.load_eval_runs(db)
    assert set(runs["run_id"]) == {"run-a", "run-b"}
    run = D.load_eval_run(db, "run-a")
    assert len(run["items"]) == 2
    assert run["aggregates"]["recall@10"]["mean"] == pytest.approx(0.5)


def test_failure_views(db):
    run = D.load_eval_run(db, "run-a")
    by_type = D.failure_by_type(run["items"])
    assert by_type.loc["RANKING", "fact"] == 1
    failed = D.failed_questions(run["items"])
    assert len(failed) == 1
    assert failed.iloc[0]["failure_label"] == "RANKING"


def test_compare_runs_paired(db):
    run_a = D.load_eval_run(db, "run-a")
    run_b = D.load_eval_run(db, "run-b")
    diff = D.compare_runs(run_a["items"], run_b["items"], metric="recall@10")
    assert diff["mean_diff"] == pytest.approx(0.0)  # (0.5,-0.5) per-question diffs cancel
    assert diff["ci95_lo"] <= diff["mean_diff"] <= diff["ci95_hi"]


def test_load_jobs(db):
    jobs = D.load_jobs(db)
    assert len(jobs) == 2
    assert set(jobs["status"]) == {"succeeded", "failed"}


def test_index_summary(db, tmp_path):
    manifest = tmp_path / "index.manifest.json"
    manifest.write_text(json.dumps({"index_version": "v1", "embedding_model": "fake-model"}))
    idx = D.index_summary(db, str(tmp_path / "index"))
    assert idx["chunks"] == 0  # traces db has no chunks in this fixture
    assert idx["embedding_model"] == "fake-model"
    assert idx["index_version"] == "v1"


def test_no_pipeline_import():
    """The dashboard layer must never import the pipeline or LLM modules."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    for rel in ("src/tracerag/dashboards/data.py", "src/tracerag/dashboards/app.py"):
        text = (root / rel).read_text()
        assert "tracerag.pipeline" not in text
        assert "tracerag.generation" not in text
