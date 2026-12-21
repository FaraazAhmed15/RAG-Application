"""TraceRAG Streamlit dashboard (Phase 5D). Thin UI over dashboards/data.py.

- READ-ONLY: renders the SQLite traces/jobs/eval tables; never imports the
  serving pipeline or LLM, never shows unredacted text or raw API keys
  (api_key_id in the DB is already a short hash).
- Config via env vars: TRACERAG_DB_PATH (default data/tracerag.db),
  TRACERAG_INDEX_DIR (default data/index).
- Data loads cached with a 30s TTL; Overview page has an auto-refresh toggle.

Run: make dash
"""

import os
import time

import pandas as pd
import streamlit as st

from tracerag.dashboards import data as D

DB = os.environ.get("TRACERAG_DB_PATH", "data/tracerag.db")
INDEX_DIR = os.environ.get("TRACERAG_INDEX_DIR", "data/index")
TTL = 30


@st.cache_data(ttl=TTL)
def _traces(db: str) -> pd.DataFrame:
    return D.load_traces(db)


@st.cache_data(ttl=TTL)
def _runs(db: str) -> pd.DataFrame:
    return D.load_eval_runs(db)


@st.cache_data(ttl=TTL)
def _run(db: str, run_id: str) -> dict | None:
    return D.load_eval_run(db, run_id)


@st.cache_data(ttl=TTL)
def _jobs(db: str) -> pd.DataFrame:
    return D.load_jobs(db)


@st.cache_data(ttl=TTL)
def _index(db: str, index_dir: str) -> dict:
    return D.index_summary(db, index_dir)


st.set_page_config(page_title="TraceRAG", layout="wide")
page = st.sidebar.radio(
    "TraceRAG", ("Overview", "Query inspector", "Eval results", "Index and jobs")
)
st.sidebar.caption(f"DB: `{DB}` (read-only)")

if page == "Overview":
    traces = _traces(DB)
    left, right = st.columns(2)
    with left:
        st.subheader("Queries per hour")
        st.bar_chart(D.queries_over_time(traces), x="hour", y="count")
        st.subheader("Cache hit rate")
        st.metric("hit rate", f"{D.cache_hit_rate(traces):.0%}")
        st.subheader("Abstain rate")
        st.metric("abstain rate", f"{D.abstain_summary(traces)[0]:.0%}")
    with right:
        st.subheader("Total latency (ms)")
        st.write(D.total_latency_percentiles(traces))
        st.subheader("Stage latency percentiles (ms)")
        st.dataframe(D.stage_percentiles(traces))
        st.subheader("Cost per day (USD)")
        st.bar_chart(D.cost_per_day(traces), x="day", y="cost")
    if st.checkbox("Auto-refresh (30s)"):
        time.sleep(30)
        st.cache_data.clear()
        st.rerun()

elif page == "Query inspector":
    traces = _traces(DB)
    if traces.empty:
        st.info("No traces yet.")
    else:
        qid = st.selectbox("query_id", traces["query_id"].tolist())
        row = traces[traces["query_id"] == qid].iloc[0]
        st.write("**Question (redacted):**", row["question_redacted"])
        st.write("**Answer (redacted):**", row["answer_redacted"])
        st.write("**Abstain reason:**", row["abstain_reason"] or "-")
        wf = pd.DataFrame(
            [(s, float(ms)) for s, ms in (row["stage_latencies"] or {}).items()],
            columns=["stage", "ms"],
        ).sort_values("ms", ascending=False)
        st.subheader("Stage-latency waterfall")
        st.bar_chart(wf, x="stage", y="ms")
        left, right = st.columns(2)
        with left:
            st.subheader("Retrieved")
            st.dataframe(pd.DataFrame({"chunk_id": row["retrieved"]}))
        with right:
            st.subheader("Reranked (order = best first)")
            st.dataframe(pd.DataFrame({"chunk_id": row["reranked"]}))

elif page == "Eval results":
    runs = _runs(DB)
    if runs.empty:
        st.info("No eval runs yet.")
    else:
        pick_a = st.selectbox("Run", runs["run_id"].tolist())
        run = _run(DB, pick_a)
        assert run is not None
        agg = run["aggregates"]
        for metric in ("recall@10", "faithfulness"):
            if metric in agg:
                m = agg[metric]
                st.metric(
                    f"{metric} (mean)",
                    f"{m['mean']:.3f}",
                    f"95% CI [{m['ci95_lo']:.3f}, {m['ci95_hi']:.3f}]",
                )
        st.subheader("Failure labels by question type")
        st.bar_chart(D.failure_by_type(run["items"]))
        st.subheader("Failed questions")
        st.dataframe(D.failed_questions(run["items"]))
        other = st.selectbox("Compare with", [r for r in runs["run_id"].tolist() if r != pick_a])
        if other and st.button("Compare"):
            run_b = _run(DB, other)
            assert run_b is not None
            diff = D.compare_runs(run["items"], run_b["items"], metric="recall@10")
            sig = "significant" if diff["ci95_lo"] > 0 or diff["ci95_hi"] < 0 else "not significant"
            st.write(
                f"Δ recall@10 ({pick_a} - {other}): {diff['mean_diff']:+.3f}, "
                f"95% CI [{diff['ci95_lo']:.3f}, {diff['ci95_hi']:.3f}] — {sig}"
            )

else:  # Index and jobs
    idx = _index(DB, INDEX_DIR)
    c1, c2, c3 = st.columns(3)
    c1.metric("index_version", idx["index_version"] or "-")
    c2.metric("chunks", idx["chunks"])
    c3.metric("embedding model", idx["embedding_model"] or "-")
    st.subheader("Ingest / eval jobs")
    st.dataframe(_jobs(DB))
