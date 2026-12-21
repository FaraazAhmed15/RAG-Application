"""Read-only data access for the Streamlit dashboard (Phase 5D).

- Every connection opens SQLite in read-only URI mode (`mode=ro`); the dashboard
  can never mutate production data.
- Pure functions returning pandas DataFrames/dicts; missing DB files yield
  empty frames so a fresh deployment renders instead of crashing.
- NEVER imports the serving pipeline or the LLM modules: the dashboard only
  reads already-redacted columns (question_redacted / answer_redacted / api_key_id
  is a short hash, never the raw key).
"""

import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

STAGES = ("embed", "vector", "bm25", "fuse", "rerank", "llm")
TRACES_COLUMNS = [
    "query_id",
    "created_at",
    "api_key_id",
    "question_redacted",
    "answer_redacted",
    "abstained",
    "abstain_reason",
    "cache_hit",
    "total_latency_ms",
    "stage_latencies",
    "retrieved",
    "reranked",
    "tokens_in",
    "tokens_out",
    "cost",
    "index_version",
    "error",
]


def _ro_connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _empty_traces() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in TRACES_COLUMNS})


def load_traces(db_path: str) -> pd.DataFrame:
    """All traces (redacted text only), stage latencies parsed to dicts."""
    if not Path(db_path).exists():
        return _empty_traces()
    with _ro_connect(db_path) as conn:
        rows = conn.execute(
            "SELECT query_id, created_at, api_key_id, question_redacted, answer_redacted,"
            " abstained, abstain_reason, cache_hit, total_latency_ms, stage_latencies_json,"
            " retrieved_json, reranked_json, tokens_in, tokens_out, cost, index_version, error"
            " FROM traces ORDER BY created_at"
        ).fetchall()
    if not rows:
        return _empty_traces()
    df = pd.DataFrame([dict(r) for r in rows])
    df = df.rename(
        columns={
            "stage_latencies_json": "stage_latencies",
            "retrieved_json": "retrieved",
            "reranked_json": "reranked",
        }
    )
    for col in ("stage_latencies", "retrieved", "reranked"):
        df[col] = df[col].apply(json.loads)
    df["abstained"] = df["abstained"].astype(bool)
    df["cache_hit"] = df["cache_hit"].astype(bool)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    return df


def queries_over_time(traces: pd.DataFrame) -> pd.DataFrame:
    """Queries per hour; returns columns [hour, count]."""
    if traces.empty:
        return pd.DataFrame(
            {"hour": pd.Series(dtype="datetime64[ns, UTC]"), "count": pd.Series(dtype="int")}
        )
    per_hour = traces.groupby(pd.Grouper(key="created_at", freq="h")).size()
    return per_hour.rename_axis("hour").reset_index(name="count")


def stage_percentiles(
    traces: pd.DataFrame, percentiles: tuple[int, ...] = (50, 95)
) -> pd.DataFrame:
    """p50/p95 latency per pipeline stage (ms), exploded from stage_latencies."""
    rows: list[dict[str, Any]] = []
    for stages in traces["stage_latencies"]:
        for stage, ms in (stages or {}).items():
            rows.append({"stage": stage, "ms": float(ms)})
    if not rows:
        return pd.DataFrame(
            {
                "stage": pd.Series(dtype=str),
                "p50": pd.Series(dtype=float),
                "p95": pd.Series(dtype=float),
            }
        )
    long = pd.DataFrame(rows)
    out = long.groupby("stage")["ms"].quantile([p / 100 for p in percentiles]).unstack()
    out.columns = [f"p{p}" for p in percentiles]
    return out.reset_index()


def total_latency_percentiles(traces: pd.DataFrame) -> dict[str, float]:
    ms = traces["total_latency_ms"] if not traces.empty else pd.Series(dtype=float)
    return {
        "p50": float(ms.quantile(0.5)) if len(ms) else 0.0,
        "p95": float(ms.quantile(0.95)) if len(ms) else 0.0,
    }


def cache_hit_rate(traces: pd.DataFrame) -> float:
    if traces.empty:
        return 0.0
    return float(traces["cache_hit"].mean())


def error_rate(traces: pd.DataFrame) -> float:
    if traces.empty:
        return 0.0
    return float(traces["error"].notna().mean())


def abstain_summary(traces: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """(overall abstain rate, counts per reason sorted desc)."""
    if traces.empty:
        return 0.0, pd.DataFrame({"reason": pd.Series(dtype=str), "count": pd.Series(dtype=int)})
    rate = float(traces["abstained"].mean())
    counts = (
        traces["abstain_reason"]
        .dropna()
        .value_counts()
        .rename_axis("reason")
        .reset_index(name="count")
    )
    return rate, counts


def cost_per_day(traces: pd.DataFrame) -> pd.DataFrame:
    """USD cost per UTC day; columns [day, cost]."""
    if traces.empty:
        return pd.DataFrame({"day": pd.Series(dtype=str), "cost": pd.Series(dtype=float)})
    per_day = traces.groupby(traces["created_at"].dt.date)["cost"].sum()
    return per_day.rename("cost").rename_axis("day").reset_index().astype({"day": str})


def _eval_conn(db_path: str) -> sqlite3.Connection | None:
    return _ro_connect(db_path) if Path(db_path).exists() else None


def load_eval_runs(db_path: str) -> pd.DataFrame:
    conn = _eval_conn(db_path)
    if conn is None:
        return pd.DataFrame()
    try:
        rows = conn.execute(
            "SELECT run_id, config_hash, split, timestamp, accepted FROM eval_runs"
            " ORDER BY timestamp DESC",
        ).fetchall()
    finally:
        conn.close()
    return pd.DataFrame([dict(r) for r in rows])


def load_eval_run(db_path: str, run_id: str) -> dict[str, Any] | None:
    conn = _eval_conn(db_path)
    if conn is None:
        return None
    try:
        row = conn.execute("SELECT * FROM eval_runs WHERE run_id=?", (run_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    d = dict(row)
    d["aggregates"] = json.loads(d["aggregates_json"])
    d["items"] = json.loads(d["items_json"])
    d["config"] = json.loads(d["config_json"])
    return d


def failure_by_type(items: list[dict[str, Any]]) -> pd.DataFrame:
    """Failure label counts per question type (stacked-bar ready)."""
    df = pd.DataFrame(items) if items else pd.DataFrame(columns=["failure_label", "question_type"])
    if df.empty:
        return pd.DataFrame()
    ct = df.groupby(["failure_label", "question_type"]).size().unstack(fill_value=0)
    return ct


def failed_questions(items: list[dict[str, Any]]) -> pd.DataFrame:
    """Failed questions with label + evidence (question text is eval-side, not user PII)."""
    rows = [
        {
            "question_id": i["question_id"],
            "question_type": i["question_type"],
            "failure_label": i["failure_label"],
            "reason": i.get("reason", ""),
            "evidence": json.dumps(i.get("evidence") or {}),
            "abstained": i.get("abstained", False),
            "answer": i.get("answer", ""),
        }
        for i in (items or [])
        if i.get("failure_label") not in (None, "PASS")
    ]
    return pd.DataFrame(rows)


def compare_runs(
    items_a: list[dict[str, Any]], items_b: list[dict[str, Any]], metric: str = "recall@10"
) -> dict[str, float]:
    """Paired bootstrap diff a-b on `metric` over the same questions."""
    from tracerag.eval.metrics import paired_bootstrap_diff

    a = {i["question_id"]: i["metrics"][metric] for i in items_a}
    b = {i["question_id"]: i["metrics"][metric] for i in items_b}
    shared = sorted(set(a) & set(b))
    return paired_bootstrap_diff([a[q] for q in shared], [b[q] for q in shared])


def load_jobs(db_path: str) -> pd.DataFrame:
    conn = _eval_conn(db_path)
    if conn is None:
        return pd.DataFrame()
    try:
        rows = conn.execute(
            "SELECT job_id, type, status, created_at, started_at, finished_at, progress, error"
            " FROM jobs ORDER BY created_at DESC"
        ).fetchall()
    finally:
        conn.close()
    return pd.DataFrame([dict(r) for r in rows])


def index_summary(db_path: str, index_dir: str) -> dict[str, Any]:
    """index_version + chunk count (SQLite) + embedding model (manifest, optional)."""
    chunks = 0
    if Path(db_path).exists():
        with _ro_connect(db_path) as conn:
            try:
                chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            except sqlite3.OperationalError:
                chunks = 0
    version, model = "", ""
    manifest = Path(f"{index_dir}.manifest.json")
    if manifest.exists():
        with open(manifest) as f:
            m = json.load(f)
        version, model = str(m.get("index_version", "")), str(m.get("embedding_model", ""))
    if not version and not Path(db_path).exists():
        pass
    elif not version and Path(db_path).exists():
        df = load_traces(db_path)
        if not df.empty:
            version = str(df["index_version"].iloc[-1])
    return {"index_version": version, "chunks": chunks, "embedding_model": model}
