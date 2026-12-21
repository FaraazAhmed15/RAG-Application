"""Retrieval and answer metrics (Phase 4B). Pure functions, no I/O, numpy for bootstrap.

Definitions
-----------
- recall_at_k: |gold ∩ ranked[:k]| / |gold|. For multi-chunk gold this is the FRACTION of
  gold chunks retrieved in the top k (0.0 when gold is empty).
- hit_rate_at_k: 1.0 if at least one gold chunk is in the top k, else 0.0.
- mrr: 1/rank of the first gold chunk in the ranked list, 0.0 if none (or gold empty).
- ndcg_at_k: binary-relevance NDCG = DCG / IDCG where DCG = sum over gold hits at rank r of
  1/log2(r+1) (1-based), IDCG uses min(|gold|, k) ideal hits at the top ranks.
- Unanswerable items are EXCLUDED from retrieval metrics by the runner and scored only on
  abstention (see abstention_metrics).
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

KS = (1, 5, 10)
BOOTSTRAP_RESAMPLES = 1000


def _topk(ranked: list[str], k: int) -> list[str]:
    return ranked[:k] if k > 0 else []


def recall_at_k(ranked: list[str], gold: set[str] | set[int], k: int) -> float:
    """Fraction of gold chunks present in the top k (0.0 if gold is empty)."""
    if not gold:
        return 0.0
    return len(gold & set(_topk(ranked, k))) / len(gold)


def hit_rate_at_k(ranked: list[str], gold: set[str] | set[int], k: int) -> float:
    """1.0 if any gold chunk appears in the top k, else 0.0."""
    if not gold:
        return 0.0
    return 1.0 if gold & set(_topk(ranked, k)) else 0.0


def mrr(ranked: list[str], gold: set[str] | set[int]) -> float:
    """Reciprocal rank of the first gold hit; 0.0 if no hit or empty gold."""
    if not gold:
        return 0.0
    for i, cid in enumerate(ranked, 1):
        if cid in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], gold: set[str] | set[int], k: int) -> float:
    """Binary-relevance NDCG@k (see module docstring)."""
    if not gold:
        return 0.0
    top = _topk(ranked, k)
    dcg = sum(1.0 / math.log2(i + 2) for i, cid in enumerate(top) if cid in gold)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def abstention_metrics(results: list[tuple[bool, bool]]) -> dict[str, float]:
    """Abstention quality over (is_unanswerable, abstained) pairs.

    precision: of items where the system abstained, fraction truly unanswerable.
    recall: of unanswerable items, fraction where the system abstained (1.0 if none).
    false_abstain_rate: fraction of answerable items wrongly abstained on.
    """
    tp = sum(1 for u, a in results if u and a)
    fp = sum(1 for u, a in results if not u and a)
    fn = sum(1 for u, a in results if u and not a)
    n_unans = sum(1 for u, _ in results if u)
    n_ans = len(results) - n_unans
    return {
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if n_unans else 1.0,
        "false_abstain_rate": fp / n_ans if n_ans else 0.0,
    }


_NUM_RE = None  # compiled lazily to keep module import cheap


def _first_number(text: str) -> float | None:
    global _NUM_RE
    if _NUM_RE is None:
        import re

        _NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
    m = _NUM_RE.search(text.replace(",", ""))
    return float(m.group()) if m else None


def numeric_match(pred: str, gold: str, rel_tol: float = 0.05) -> bool:
    """True if the first number in pred matches the first number in gold within rel_tol."""
    p, g = _first_number(pred), _first_number(gold)
    if p is None or g is None:
        return False
    return math.isclose(p, g, rel_tol=rel_tol, abs_tol=1e-9)


_PUNCT_RE = None


def _normalize(text: str) -> str:
    global _PUNCT_RE
    if _PUNCT_RE is None:
        import re

        _PUNCT_RE = re.compile(r"[^\w\s]")
    return " ".join(_PUNCT_RE.sub("", text.lower()).split())


def text_match(pred: str, gold: str) -> bool:
    """Normalized exact match, else the normalized gold contained in the normalized pred."""
    if not gold:
        return False
    p, g = _normalize(pred), _normalize(gold)
    return p == g or g in p


def _bootstrap_ci(
    values: np.typing.NDArray[np.float64], seed: int, resamples: int = BOOTSTRAP_RESAMPLES
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    idx = rng.integers(0, n, size=(resamples, n))
    means = values[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def aggregate(
    per_item_scores: list[float],
    group_by: list[str] | None = None,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Mean score per group plus a seeded bootstrap 95% CI (1000 resamples, numpy).

    group_by is a parallel list of group labels (item type etc.); None -> one "all" group.
    Returns {group: {"mean": m, "ci95": (lo, hi), "n": count}}.
    """
    labels = group_by if group_by is not None else ["all"] * len(per_item_scores)
    if len(labels) != len(per_item_scores):
        raise ValueError("group_by must match per_item_scores length")
    out: dict[str, dict[str, float]] = {}
    buckets: dict[str, list[float]] = defaultdict(list)
    for label, s in zip(labels, per_item_scores, strict=True):
        buckets[label].append(float(s))
    for label, vals in buckets.items():
        arr = np.asarray(vals)
        lo, hi = _bootstrap_ci(arr, seed)
        out[label] = {"mean": float(arr.mean()), "ci95_lo": lo, "ci95_hi": hi, "n": len(vals)}
    return out


def paired_bootstrap_diff(
    scores_a: list[float], scores_b: list[float], seed: int = 0
) -> dict[str, float]:
    """Paired bootstrap for the mean difference a-b over the same questions.

    Returns {"mean_diff": d, "ci95": (lo, hi)}; CI excludes 0 -> significant improvement.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError("scores must be paired (same questions)")
    diffs = np.asarray([float(a) - float(b) for a, b in zip(scores_a, scores_b, strict=True)])
    lo, hi = _bootstrap_ci(diffs, seed)
    return {"mean_diff": float(diffs.mean()), "ci95_lo": lo, "ci95_hi": hi}
