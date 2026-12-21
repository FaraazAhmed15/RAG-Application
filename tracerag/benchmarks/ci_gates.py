"""CI gates (Phase 4D). Gates (docs/EVALUATION.md), dev split only, small smoke subset:

- HNSW recall@10 vs brute force >= 0.95 (skipped when the run has no hnsw_recall@10).
- retrieval recall@10 on dev not down > 2 points vs the last accepted run.
- faithfulness not down > 3 points.
- p95 retrieval latency not up > 20%.

Judge results come from the disk cache, so CI stays fast and free. CLI:
  python -m benchmarks.ci_gates check   --candidate C.json [--baseline B.json]
  python -m benchmarks.ci_gates accept  --candidate C.json --baseline-out B.json
Exit code 1 on any violation with a clear message.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HNSW_MIN = 0.95
MAX_RECALL_DROP = 0.02
MAX_FAITH_DROP = 0.03
MAX_LATENCY_UP = 0.20
DEFAULT_BASELINE = "reports/baseline.json"
DEFAULT_CANDIDATE = "reports/last_run.json"


def gate_hnsw_recall(hnsw_recall: float | None) -> tuple[bool, str]:
    if hnsw_recall is None:
        return True, "hnsw_recall@10: skipped (not measured in this run)"
    ok = hnsw_recall >= HNSW_MIN
    msg = f"hnsw_recall@10={hnsw_recall:.3f} (min {HNSW_MIN})"
    return ok, msg


def gate_not_down(name: str, current: float, baseline: float, max_drop: float) -> tuple[bool, str]:
    drop = baseline - current
    ok = drop <= max_drop
    msg = (
        f"{name}={current:.3f} vs baseline {baseline:.3f} "
        f"(drop {drop * 100:.1f} pts, max {max_drop * 100:.0f})"
    )
    return ok, msg


def gate_faithfulness(current: float, baseline: float) -> tuple[bool, str]:
    return gate_not_down("faithfulness", current, baseline, MAX_FAITH_DROP)


def gate_latency(current: float, baseline: float) -> tuple[bool, str]:
    up = (current - baseline) / baseline if baseline else 0.0
    ok = up <= MAX_LATENCY_UP
    msg = (
        f"p95_retrieval_ms={current:.1f} vs baseline {baseline:.1f} "
        f"(+{up * 100:.1f}%, max +{MAX_LATENCY_UP * 100:.0f}%)"
    )
    return ok, msg


def run_gates(
    candidate: dict[str, float], baseline: dict[str, float] | None
) -> list[tuple[bool, str]]:
    """Evaluate all gates. candidate/baseline hold aggregate means (candidate may add
    hnsw_recall@10)."""
    results: list[tuple[bool, str]] = [gate_hnsw_recall(candidate.get("hnsw_recall@10"))]
    if baseline is None:
        results.append((True, "no accepted baseline yet: comparison gates skipped (first run)"))
        return results
    results.append(
        gate_not_down("recall@10", candidate["recall@10"], baseline["recall@10"], MAX_RECALL_DROP)
    )
    results.append(gate_faithfulness(candidate["faithfulness"], baseline["faithfulness"]))
    results.append(gate_latency(candidate["p95_retrieval_ms"], baseline["p95_retrieval_ms"]))
    return results


def _load(path: str) -> dict[str, float]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="benchmarks.ci_gates")
    p.add_argument("cmd", choices=["check", "accept"])
    p.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    p.add_argument("--baseline", default=DEFAULT_BASELINE)
    p.add_argument("--baseline-out", default=DEFAULT_BASELINE)
    args = p.parse_args(argv)
    if not Path(args.candidate).exists():
        print(f"error: candidate not found: {args.candidate}", file=sys.stderr)
        return 1
    cand = _load(args.candidate)
    if args.cmd == "accept":
        Path(args.baseline_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.baseline_out).write_text(json.dumps(cand, indent=2), encoding="utf-8")
        print(f"accepted run; baseline written to {args.baseline_out}")
        return 0
    baseline = _load(args.baseline) if Path(args.baseline).exists() else None
    results = run_gates(cand, baseline)
    failed = False
    for ok, msg in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {msg}")
        failed |= not ok
    if failed:
        print("CI gates violated", file=sys.stderr)
        return 1
    print("all CI gates passed (dev split, cached judge results)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
