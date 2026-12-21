"""Failure classifier (Phase 4C): label WHY each eval item failed, from gold + trace.

Decision order (pure function of its inputs; first match wins):
  0. Unanswerable item: abstained -> ABSTAIN_OK; answered -> FALSE_ANSWER.
  1. Answerable but abstained: gold chunk in the final reranked context -> ABSTAIN_WRONG
     (generation-side). Otherwise fall through to steps 2-3 (CHUNKING / RETRIEVAL); if gold
     was retrieved but lost by the reranker, ABSTAIN_WRONG (documented fallback).
  2. CHUNKING: no evidence span is fully contained in a single chunk AND the answer failed.
     Evidence records how many spans were split.
  3. RETRIEVAL: no gold chunk id appears in trace.retrieved_ids (top retrieve_k).
  4. RANKING: gold chunks retrieved but absent from trace.reranked_ids (final rerank_k).
  5. GENERATION: gold chunk in the final context but the answer is incorrect or unfaithful
     per the judge (JudgeOutcome.verdict != "correct" or faithfulness < 1.0).
  6. PASS otherwise.

Order is configurable ONLY through FailureConfig flags (documented); the default matches the
order above exactly.

Known limitation (by design): the chunk-level "fully contains the evidence" check is a PROXY
for real chunk quality. Multi-hop questions whose spans live in different chunks are flagged
CHUNKING even when each chunk is individually fine, and can be mislabeled; judge-based
GENERATION/RANKING boundaries are also only as good as the judge.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Literal

from tracerag.config import Settings
from tracerag.eval.golden import GoldenItem, GoldMapping
from tracerag.types import Trace

Label = Literal[
    "PASS",
    "CHUNKING",
    "RETRIEVAL",
    "RANKING",
    "GENERATION",
    "ABSTAIN_OK",
    "ABSTAIN_WRONG",
    "FALSE_ANSWER",
]


@dataclass
class JudgeOutcome:
    """Distilled judge signals for one item (None when the system abstained)."""

    verdict: str | None = None  # correct | partially | incorrect | None
    faithfulness: float | None = None  # supported/total claims, or None


@dataclass
class FailureConfig:
    """Documented flags reordering the decision sequence. Defaults = documented order."""

    chunking_before_retrieval: bool = True  # False: RETRIEVAL wins over CHUNKING
    ranking_before_generation: bool = True  # False: GENERATION wins over RANKING


@dataclass
class FailureLabel:
    label: Label
    evidence: dict[str, object] = field(default_factory=dict)
    question_type: str = ""
    id: str = ""
    answer: str = ""


def _seq(chunk_id: str) -> int | None:
    """Chunk sequence number from id ``<doc_id>-<seq:04d>``; None if not parseable."""
    try:
        return int(chunk_id.rsplit("-", 1)[-1])
    except ValueError:
        return None


def _gold_ranks(trace: Trace, gold: set[int]) -> dict[str, int]:
    """Chunk id -> 1-based rank for gold chunks found in trace.retrieved_ids."""
    return {
        cid: i + 1
        for i, cid in enumerate(trace.retrieved_ids)
        if (s := _seq(cid)) is not None and s in gold
    }


def _gold_in(trace: Trace, gold: set[int]) -> bool:
    return any((s := _seq(cid)) is not None and s in gold for cid in trace.reranked_ids)


def _answer_failed(judge: JudgeOutcome | None) -> bool:
    if judge is None:
        return True
    if judge.verdict is not None and judge.verdict != "correct":
        return True
    return judge.faithfulness is not None and judge.faithfulness < 1.0


def classify(
    item: GoldenItem,
    gold_mapping: GoldMapping,
    trace: Trace,
    judge_result: JudgeOutcome | None,
    settings: Settings,
    flags: FailureConfig | None = None,
) -> FailureLabel:
    """Classify one eval item (see module docstring for the exact decision order)."""
    cfg = flags or FailureConfig()
    abstained = trace.abstain_reason is not None
    gold = set(gold_mapping.chunk_ids)
    ev: dict[str, object] = {
        "gold_chunk_ids": sorted(gold),
        "abstained": abstained,
        "abstain_reason": trace.abstain_reason,
        "verdict": judge_result.verdict if judge_result else None,
        "faithfulness": judge_result.faithfulness if judge_result else None,
    }

    def result(label: Label, extra: dict[str, object] | None = None) -> FailureLabel:
        return FailureLabel(
            label=label,
            evidence={**ev, **(extra or {})},
            question_type=item.type,
            id=item.id,
            answer=trace.answer,
        )

    # 0. unanswerable
    if item.type == "unanswerable":
        return result("ABSTAIN_OK" if abstained else "FALSE_ANSWER")

    retrieved_ranks = _gold_ranks(trace, gold)
    in_context = _gold_in(trace, gold)
    failed = _answer_failed(judge_result)
    ev["gold_retrieved_ranks"] = retrieved_ranks
    ev["gold_in_final_context"] = in_context
    ev["answer_failed"] = failed

    # 1. answerable but abstained
    if abstained:
        if in_context:
            return result("ABSTAIN_WRONG", {"why": "gold chunk was in the final context"})
        if not gold_mapping.fully_contained_in_single_chunk and item.evidence:
            return result("CHUNKING", {"split_spans": _split_spans(gold_mapping)})
        if not retrieved_ranks:
            return result("RETRIEVAL", {"why": "gold never retrieved; abstained"})
        return result("ABSTAIN_WRONG", {"why": "gold retrieved but lost before generation"})

    # 2./3. chunking vs retrieval (order configurable)
    chunking_hit = not gold_mapping.fully_contained_in_single_chunk and item.evidence and failed
    retrieval_hit = not retrieved_ranks and failed
    if cfg.chunking_before_retrieval:
        if chunking_hit:
            return result("CHUNKING", {"split_spans": _split_spans(gold_mapping)})
        if retrieval_hit:
            return result("RETRIEVAL")
    else:
        if retrieval_hit:
            return result("RETRIEVAL")
        if chunking_hit:
            return result("CHUNKING", {"split_spans": _split_spans(gold_mapping)})

    # 4./5. ranking vs generation (order configurable)
    ranking_hit = retrieved_ranks and not in_context and failed
    generation_hit = in_context and failed
    if cfg.ranking_before_generation:
        if ranking_hit:
            return result("RANKING")
        if generation_hit:
            return result("GENERATION")
    else:
        if generation_hit:
            return result("GENERATION")
        if ranking_hit:
            return result("RANKING")

    return result("PASS")


def _split_spans(gold_mapping: GoldMapping) -> int:
    """Number of evidence spans intersecting 2+ chunks (or none at all)."""
    return sum(1 for spans in gold_mapping.span_chunk_ids if len(spans) != 1)


def breakdown(labels: list[FailureLabel]) -> dict[str, object]:
    """Counts and percentages of each label, overall and per question type.

    {label: {"count": n, "pct": percent}} under "overall" and "by_type"[type].
    """
    overall: dict[str, list[int]] = defaultdict(lambda: [0])
    by_type: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0]))
    for fl in labels:
        overall[fl.label][0] += 1
        if fl.question_type:
            by_type[fl.question_type][fl.label][0] += 1
    n_total = len(labels)

    def fmt(counts: dict[str, list[int]], n: int) -> dict[str, dict[str, float]]:
        return {
            lab: {"count": c[0], "pct": round(c[0] / n * 100, 1) if n else 0.0}
            for lab, c in sorted(counts.items())
        }

    overall_out = fmt(overall, n_total)
    by_type_out: dict[str, dict[str, dict[str, float]]] = {}
    for t, counts in by_type.items():
        by_type_out[t] = fmt(counts, sum(c[0] for c in counts.values()))
    return {"overall": overall_out, "by_type": by_type_out}


def export_failures_csv(items: list[GoldenItem], labels: list[FailureLabel], path: str) -> None:
    """CSV for manual inspection: id, question, type, label, answer, evidence (JSON)."""
    by_id = {it.id: it for it in items}
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "type", "label", "answer", "evidence"])
        for fl in labels:
            it = by_id.get(fl.id)
            w.writerow(
                [
                    fl.id,
                    it.question if it else "",
                    fl.question_type,
                    fl.label,
                    fl.answer,
                    json.dumps(fl.evidence, ensure_ascii=False, sort_keys=True),
                ]
            )
