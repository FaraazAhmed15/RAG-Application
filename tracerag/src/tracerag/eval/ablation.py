"""Ablation sweeps (Phase 4D): one-factor-at-a-time by default, full grid is expensive.

Grid (docs/EVALUATION.md): chunk_size {256,512,1024} x retrieval {vector,bm25,hybrid} x
rerank {off,on} x ef_search {20,50,100} = 54 configs. OFAT varies one factor around a
baseline. The CLI always prints the estimated number of LLM/judge calls first and refuses
to run without --yes.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from typing import Any

from tracerag.eval.metrics import paired_bootstrap_diff
from tracerag.eval.runner import EvalConfig

GRID: dict[str, list[Any]] = {
    "chunk_size": [256, 512, 1024],
    "mode": ["vector", "bm25", "hybrid"],
    "rerank": [False, True],
    "ef_search": [20, 50, 100],
}
BASELINE = EvalConfig(chunk_size=512, mode="hybrid", rerank=True, ef_search=50)


def ofat_configs(baseline: EvalConfig = BASELINE) -> list[EvalConfig]:
    """Vary ONE factor at a time around the baseline (baseline itself excluded)."""
    out: list[EvalConfig] = []
    for name, values in GRID.items():
        for v in values:
            if getattr(baseline, name) == v:
                continue
            out.append(replace(baseline, **{name: v}))
    return out


def full_grid_configs(baseline: EvalConfig = BASELINE) -> list[EvalConfig]:
    """All 54 grid combinations (expensive; use OFAT unless you mean it)."""
    out = [baseline]
    for name, values in GRID.items():
        out = [replace(c, **{name: v}) for c in out for v in values]
    return out


def estimate_calls(
    n_questions: int, n_configs: int, judge_calls_per_item: int = 2
) -> dict[str, int]:
    """Estimated LLM calls: one answer + judge_calls_per_item judge calls per (question,
    config). Judge results are disk-cached, so reruns of identical prompts are free."""
    answers = n_questions * n_configs
    judge_calls = answers * judge_calls_per_item
    return {
        "answers": answers,
        "judge_calls": judge_calls,
        "total": answers + judge_calls,
        "configs": n_configs,
    }


def compare(
    run_a: dict[str, Any], run_b: dict[str, Any], metric: str = "recall@10", seed: int = 0
) -> dict[str, float]:
    """Paired bootstrap (same questions) for run_a - run_b on `metric`.

    Every claimed improvement must come with the returned 95% CI.
    """
    a: dict[str, float] = {}
    b: dict[str, float] = {}
    for run, into in ((run_a, a), (run_b, b)):
        for it in run["items"]:
            scores = it["scores"]
            if metric not in scores:
                raise ValueError(f"metric {metric!r} missing from run items")
            into[str(it["question_id"])] = float(scores[metric])
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError(f"no common questions between runs for metric {metric}")
    va = [a[q] for q in common]
    vb = [b[q] for q in common]
    res = paired_bootstrap_diff(va, vb, seed=seed)
    res["n"] = float(len(common))
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tracerag.eval.ablation")
    p.add_argument("cmd", nargs="?", default="plan", choices=["plan", "run"])
    p.add_argument("--questions", type=int, default=0, help="number of golden questions")
    p.add_argument("--full-grid", action="store_true", help="all 54 configs (expensive)")
    p.add_argument("--yes", action="store_true", help="confirm the estimated cost and run")
    p.add_argument("--dry-run", action="store_true", help="with --yes: stop before running")
    args = p.parse_args(argv)
    configs = full_grid_configs() if args.full_grid else ofat_configs()
    n_q = args.questions
    est = estimate_calls(n_q, len(configs))
    print(f"configs: {len(configs)} ({'full grid' if args.full_grid else 'one-factor-at-a-time'})")
    print(
        f"estimated LLM calls for {n_q} questions: {est['answers']} answers + "
        f"{est['judge_calls']} judge = {est['total']} total (judge results disk-cached)"
    )
    if args.cmd == "run" and not args.yes:
        print("refusing to run without --yes (estimate above)")
        return 2
    if args.dry_run or args.cmd == "plan":
        print("plan only: nothing executed")
        return 0
    # Real runs wire the production stack (SentenceTransformerEmbedder, OllamaLLM);
    # heavy execution lives outside unit tests by design.
    print("run requested; wire real components via tracerag.eval.runner.run_eval")
    return 0


if __name__ == "__main__":
    sys.exit(main())
