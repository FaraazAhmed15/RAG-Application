"""Tests for the scalability report generator (Phase 6F): pure parsing helpers
plus PNG-writing smoke tests with monkeypatched output dir. No network."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks import report

SUMMARY_HEADER = (
    "index,n,status,build_seconds,build_seconds_min,build_seconds_max,"
    "build_peak_rss_mb,index_size_bytes,recall,recall_min,recall_max,"
    "latency_p50_ms,latency_p95_ms,qps,vectors_inserted,error"
)
SUMMARY_CSV = (
    SUMMARY_HEADER + "\nbrute@ef10,10000,ok,0.030,0.028,0.032,120.0,1,0.9985,0.9985,0.9985,"
    "0.471,0.522,2,9900,"
    + "\nhnsw@ef10,10000,ok,19.900,19.800,20.000,150.0,1,0.8800,0.8700,0.8900,"
    "0.236,0.297,4,9900,"
    + "\nhnsw@ef50,10000,ok,20.100,20.000,20.200,151.0,1,0.9960,0.9950,0.9970,"
    "0.513,0.562,1,9900,"
    + "\nfaiss_hnsw@ef50,10000,ok,1.330,1.320,1.340,160.0,1,0.9965,0.9965,0.9965,"
    "0.055,0.081,1,9900,"
)

OPT_LOG = """# HNSW optimization log (Phase 6B)

| # | change | build s | p50 ms | recall@10 (ef=50) | kept? |
|---|--------|---------|--------|-------------------|-------|
| 0 | baseline (per-pair dots) | 61.6 | 0.666 | 0.9915 | — |

## Verification (final, benchmarks.run_index n=20k clustered, ef=50)

| version | build s | p50 ms | recall@10 |
|---------|---------|--------|-----------|
| baseline | 61.6 | 0.666 | 0.9915 |
| final    | 40.9 | 0.672 | 0.9915 |
"""

SHARD_HEADER = (
    "n_shards,docs,chunks,k,recall,p50_ms,p95_ms,build_s,per_shard_rss_mb,"
    "unsharded_p50_ms,unsharded_p95_ms"
)
SHARD_CSV = (
    SHARD_HEADER
    + "\n1,500,1000,10,1.0000,5.100,5.200,0.900,12.50,5.100,5.200"
    + "\n2,500,1000,10,1.0000,8.300,8.400,1.100,7.20,5.100,5.200"
)


class TestParsing:
    def test_parse_csv_coerces_numbers_keeps_empty(self) -> None:
        rows = report.parse_csv(SUMMARY_CSV)
        assert rows[0]["n"] == 10000.0
        assert rows[0]["recall"] == 0.9985
        assert rows[0]["error"] == ""
        assert rows[0]["index"] == "brute@ef10"  # non-numeric stays a string

    def test_base_index_and_ef(self) -> None:
        assert report.base_index("hnsw@ef50") == "hnsw"
        assert report.base_index("brute") == "brute"
        assert report.ef_of("hnsw@ef50") == 50
        assert report.ef_of("brute") is None

    def test_parse_optimization_log_only_verification_rows(self) -> None:
        rows = report.parse_optimization_log(OPT_LOG)
        assert [r["version"] for r in rows] == ["baseline", "final"]
        assert rows[0]["build_s"] == 61.6
        assert rows[1]["p50_ms"] == 0.672
        assert rows[1]["recall"] == 0.9915

    def test_parse_optimization_log_empty(self) -> None:
        assert report.parse_optimization_log("no tables here") == []

    def test_speedup_uses_fastest_hnsw_meeting_recall_goal(self) -> None:
        rows = report.parse_csv(SUMMARY_CSV)
        # hnsw@ef50 (recall 0.996, p50 0.513) qualifies; brute p50 0.471
        assert report.speedup_at_recall(rows) == [(10000, pytest.approx(0.471 / 0.513))]
        # threshold above all hnsw recalls -> no point
        assert report.speedup_at_recall(rows, threshold=0.999) == []

    def test_speedup_missing_input(self) -> None:
        assert report.speedup_at_recall([]) == []


class TestCharts:
    def test_chart_written(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(report, "OUT_DIR", tmp_path)
        rows = report.parse_csv(SUMMARY_CSV)
        assert report.chart_tradeoff(rows) == str(tmp_path / "tradeoff_recall_latency.png")
        assert (tmp_path / "tradeoff_recall_latency.png").stat().st_size > 0

    def test_optimization_chart(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(report, "OUT_DIR", tmp_path)
        assert report.chart_optimization(OPT_LOG) == str(tmp_path / "optimization_before_after.png")
        assert (tmp_path / "optimization_before_after.png").stat().st_size > 0

    def test_shard_chart(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(report, "OUT_DIR", tmp_path)
        rows = report.parse_csv(SHARD_CSV)
        assert report.chart_shard(rows) == str(tmp_path / "sharding.png")
        assert (tmp_path / "sharding.png").stat().st_size > 0

    def test_missing_data_returns_none_without_crashing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(report, "OUT_DIR", tmp_path)
        assert report.chart_tradeoff([]) is None
        assert report.chart_optimization("") is None
        assert report.chart_shard([]) is None
        assert report.chart_speedup(report.parse_csv(SUMMARY_CSV)[:1]) is None  # no hnsw row
        assert not (tmp_path / "sharding.png").exists()  # nothing written

    def test_scaling_chart_extrapolated_row_is_dashed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(report, "OUT_DIR", tmp_path)
        rows = report.parse_csv(SUMMARY_CSV)
        rows[2]["status"] = "extrapolated"  # hnsw@ef50 row
        path = report.chart_scaling(rows, "build_seconds", "build time (s)", "build_vs_n.png")
        assert path == str(tmp_path / "build_vs_n.png")
        assert (tmp_path / "build_vs_n.png").stat().st_size > 0
