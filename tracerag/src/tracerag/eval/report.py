"""Eval reports (Phase 4D): markdown tables + matplotlib charts into reports/<run_id>/.

matplotlib is a dev-only dependency; imports are lazy so runtime paths never need it.
Run dicts are loosely typed (Any) because they come from persisted JSON.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

FACTORS = ("chunk_size", "mode", "rerank", "ef_search")


def report_markdown(runs: list[dict[str, Any]]) -> str:
    """Markdown table: one row per run with metrics (means with CIs) and top failures."""
    lines = [
        "| run | config | recall@10 | faithfulness | p95 retrieval ms | top failure labels |",
        "|---|---|---|---|---|---|",
    ]
    for run in runs:
        agg = run["aggregates"]
        r10 = agg["recall@10"]
        fai = agg["faithfulness"]
        fb = agg["failure_breakdown"]["overall"]
        top = ", ".join(
            f"{lab} {v['pct']:.0f}%"
            for lab, v in sorted(fb.items(), key=lambda kv: -kv[1]["count"])[:3]
        )
        cfg = run.get("config", {})
        cfg_s = ""
        if isinstance(cfg, dict):
            cfg_s = ",".join(f"{k}={v}" for k, v in sorted(cfg.items()))
        lines.append(
            f"| {run['run_id']} | {cfg_s} | {r10['mean']:.3f} "
            f"[{r10['ci95_lo']:.3f},{r10['ci95_hi']:.3f}] | {fai['mean']:.3f} "
            f"[{fai['ci95_lo']:.3f},{fai['ci95_hi']:.3f}] | "
            f"{agg['p95_retrieval_ms']:.1f} | {top} |"
        )
    return "\n".join(lines) + "\n"


def _ensure_agg_backend() -> None:
    import matplotlib

    matplotlib.use("Agg")


def charts(runs: list[dict[str, Any]], out_dir: str) -> list[str]:
    """Write failure-breakdown stacked bar + metric-vs-factor charts with CI error bars."""
    _ensure_agg_backend()
    import matplotlib.pyplot as plt

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # 1. failure breakdown stacked bar per config
    labels: set[str] = set()
    for run in runs:
        labels.update(run["aggregates"]["failure_breakdown"]["overall"])
    run_ids = [str(run["run_id"]) for run in runs]
    bottom = [0.0] * len(runs)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for lab in sorted(labels):
        vals = [
            float(run["aggregates"]["failure_breakdown"]["overall"].get(lab, {}).get("pct", 0.0))
            for run in runs
        ]
        ax.bar(run_ids, vals, bottom=bottom, label=lab)
        bottom = [b + v for b, v in zip(bottom, vals, strict=True)]
    ax.set_ylabel("% of items")
    ax.set_title("Failure breakdown per config")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    p = str(Path(out_dir) / "failure_breakdown.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # 2. metric vs ablation factor with CI error bars (per factor, per metric)
    by_factor: dict[str, dict[Any, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        cfg = run.get("config", {})
        if isinstance(cfg, dict):
            for f in FACTORS:
                if f in cfg:
                    by_factor[f][cfg[f]].append(run)
    for factor, groups in by_factor.items():
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        xs = sorted(groups, key=lambda v: (isinstance(v, str), str(v)))
        for metric, color in (("recall@10", "tab:blue"), ("faithfulness", "tab:orange")):
            means, err_lo, err_hi = [], [], []
            for v in xs:
                rs = groups[v]
                m = sum(float(r["aggregates"][metric]["mean"]) for r in rs) / len(rs)
                lo = sum(float(r["aggregates"][metric]["ci95_lo"]) for r in rs) / len(rs)
                hi = sum(float(r["aggregates"][metric]["ci95_hi"]) for r in rs) / len(rs)
                means.append(m)
                err_lo.append(m - lo)
                err_hi.append(hi - m)
            ax.errorbar(
                [str(v) for v in xs],
                means,
                yerr=[err_lo, err_hi],
                marker="o",
                label=metric,
                color=color,
                capsize=3,
            )
        ax.set_xlabel(factor)
        ax.set_ylabel("metric mean (95% CI)")
        ax.set_title(f"Metric vs {factor}")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        p = str(Path(out_dir) / f"factor_{factor}.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)
    return written


def write_report(runs: list[dict[str, Any]], out_dir: str) -> list[str]:
    """Write report.md + charts into out_dir; returns the list of files written."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    md_path = Path(out_dir) / "report.md"
    md_path.write_text(report_markdown(runs), encoding="utf-8")
    (Path(out_dir) / "aggregates.json").write_text(
        json.dumps(
            [{"run_id": str(r.get("run_id")), "aggregates": r["aggregates"]} for r in runs],
            default=str,
        ),
        encoding="utf-8",
    )
    return [str(md_path), *charts(runs, out_dir)]
