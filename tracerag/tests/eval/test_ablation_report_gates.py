"""Tests for ablation sweeps, report generation, and CI gates (Phase 4D)."""

import json

import pytest

from tracerag.eval.ablation import GRID, compare, estimate_calls, ofat_configs
from tracerag.eval.runner import EvalConfig


class TestOfat:
    def test_one_factor_at_a_time(self):
        base = EvalConfig(chunk_size=512, mode="hybrid", rerank=True, ef_search=50)
        variants = ofat_configs(base)
        # chunk_size has 3 values (2 new), mode 3 (2 new), rerank 2 (1 new), ef_search 3 (2 new)
        assert len(variants) == 7
        for v in variants:
            diffs = [
                f
                for f in ("chunk_size", "mode", "rerank", "ef_search")
                if getattr(v, f) != getattr(base, f)
            ]
            assert len(diffs) == 1  # exactly one factor varied
        assert base not in variants

    def test_grid_covers_all_factors(self):
        assert GRID["chunk_size"] == [256, 512, 1024]
        assert GRID["mode"] == ["vector", "bm25", "hybrid"]
        assert GRID["rerank"] == [False, True]
        assert GRID["ef_search"] == [20, 50, 100]
        total = 1
        for vals in GRID.values():
            total *= len(vals)
        assert total == 3 * 3 * 2 * 3  # full grid size, documented as expensive


class TestEstimate:
    def test_call_count(self):
        est = estimate_calls(n_questions=10, n_configs=9)
        assert est["answers"] == 90
        assert est["judge_calls"] == 180  # correctness + faithfulness per item
        assert est["total"] == 270

    def test_cli_plan_is_free_and_run_requires_yes(self, capsys):
        from tracerag.eval.ablation import main

        rc = main(["plan", "--questions", "10"])
        assert rc == 0  # plan prints the estimate, executes nothing
        out = capsys.readouterr().out
        assert "estimated" in out.lower()
        rc = main(["run", "--questions", "10"])
        assert rc == 2  # refuse to run without --yes
        rc = main(["run", "--questions", "10", "--yes", "--dry-run"])
        assert rc == 0


class TestCompare:
    def test_paired_bootstrap_known_data(self):
        mk = lambda i, v: {"question_id": f"q{i}", "scores": {"recall@10": v}}  # noqa: E731
        run_a = {"items": [mk(i, 0.8) for i in range(5)]}
        run_b = {"items": [mk(i, 0.4) for i in range(5)]}
        res = compare(run_a, run_b, metric="recall@10", seed=1)
        assert res["mean_diff"] == pytest.approx(0.4)
        assert res["ci95_lo"] > 0.0  # clearly better, CI excludes zero
        assert res["n"] == 5

    def test_compare_missing_metric_raises(self):
        run_a = {"items": [{"question_id": "q1", "scores": {}}]}
        with pytest.raises(ValueError, match="recall@10"):
            compare(run_a, run_a, metric="recall@10")


class TestReport:
    def make_run(self, run_id: str, labels: dict[str, int], recall: float):
        return {
            "run_id": run_id,
            "config": {"chunk_size": 512, "mode": "hybrid"},
            "aggregates": {
                "recall@10": {
                    "mean": recall,
                    "ci95_lo": recall - 0.05,
                    "ci95_hi": recall + 0.05,
                    "n": 10,
                },
                "faithfulness": {"mean": 0.9, "ci95_lo": 0.8, "ci95_hi": 1.0, "n": 10},
                "p95_retrieval_ms": 12.0,
                "failure_breakdown": {
                    "overall": {k: {"count": v, "pct": v * 10.0} for k, v in labels.items()}
                },
            },
        }

    def test_markdown_table(self):
        from tracerag.eval.report import report_markdown

        md = report_markdown([self.make_run("r1", {"PASS": 8, "RETRIEVAL": 2}, 0.8)])
        assert "| run |" in md
        assert "r1" in md and "0.8" in md and "RETRIEVAL" in md

    def test_charts_written(self, tmp_path):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        from tracerag.eval.report import write_report

        out = str(tmp_path / "reports" / "r1")
        write_report([self.make_run("r1", {"PASS": 8, "RETRIEVAL": 2}, 0.8)], out)
        names = {p.name for p in (tmp_path / "reports" / "r1").iterdir()}
        assert "report.md" in names
        assert "failure_breakdown.png" in names
        assert any(n.startswith("factor_") for n in names)


class TestCiGates:
    def base(self) -> dict:
        return {
            "recall@10": 0.80,
            "faithfulness": 0.90,
            "p95_retrieval_ms": 100.0,
            "hnsw_recall@10": 0.99,
        }

    def test_hnsw_gate(self):
        from benchmarks.ci_gates import gate_hnsw_recall

        assert gate_hnsw_recall(0.99)[0] is True
        assert gate_hnsw_recall(0.90)[0] is False

    def test_not_down_gate(self):
        from benchmarks.ci_gates import gate_not_down

        ok = gate_not_down("recall@10", 0.77, self.base()["recall@10"], max_drop=0.02)
        assert ok[0] is False and "recall@10" in ok[1]
        ok2 = gate_not_down("recall@10", 0.785, self.base()["recall@10"], max_drop=0.02)
        assert ok2[0] is True  # exactly 1.5 pts drop is fine... 0.80-0.785=1.5pt <= 2pt
        ok3 = gate_not_down("recall@10", 0.78, self.base()["recall@10"], max_drop=0.02)
        assert ok3[0] is False  # 2pt drop -> at limit, violates (strictly more than 2? 2.0)

    def test_faithfulness_gate(self):
        from benchmarks.ci_gates import gate_faithfulness

        assert gate_faithfulness(0.88, self.base()["faithfulness"])[0] is True  # 2pt drop ok
        assert gate_faithfulness(0.85, self.base()["faithfulness"])[0] is False  # 5pt drop

    def test_latency_gate(self):
        from benchmarks.ci_gates import gate_latency

        assert gate_latency(110.0, self.base()["p95_retrieval_ms"])[0] is True  # +10%
        assert gate_latency(130.0, self.base()["p95_retrieval_ms"])[0] is False  # +30%

    def test_run_gates_pass_and_fail(self):
        from benchmarks.ci_gates import run_gates

        good = dict(self.base())
        results = run_gates(good, self.base())
        assert all(ok for ok, _ in results)
        bad = dict(self.base())
        bad["recall@10"] = 0.5
        results = run_gates(bad, self.base())
        assert any(not ok for ok, _ in results)
        assert any("recall@10" in msg for _ok, msg in results)

    def test_cli_accept_and_check(self, tmp_path):
        from benchmarks.ci_gates import main

        cand = tmp_path / "cand.json"
        base = tmp_path / "baseline.json"
        cand.write_text(json.dumps(self.base()))
        rc = main(["check", "--candidate", str(cand)])
        assert rc == 0  # no baseline yet -> pass with message
        rc = main(["accept", "--candidate", str(cand), "--baseline-out", str(base)])
        assert rc == 0 and base.exists()
        rc = main(["check", "--candidate", str(cand), "--baseline", str(base)])
        assert rc == 0
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(dict(self.base(), **{"recall@10": 0.5})))
        rc = main(["check", "--candidate", str(bad), "--baseline", str(base)])
        assert rc == 1  # gate violation -> non-zero
