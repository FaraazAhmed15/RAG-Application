"""Tests for the failure classifier (Phase 4C). One hand-built scenario per label."""

import csv
import json

from tracerag.config import get_settings
from tracerag.eval.failure import JudgeOutcome, breakdown, classify, export_failures_csv
from tracerag.eval.golden import GoldenEvidence, GoldenItem, GoldMapping
from tracerag.types import Trace

S = get_settings()


def item(type_: str = "factoid", id_: str = "q1") -> GoldenItem:
    return GoldenItem(
        id=id_,
        question="q?",
        answer="gold answer",
        type=type_,
        split="dev",
        evidence=[GoldenEvidence(source="doc1", start=0, end=10, text="0123456789")],
    )


def trace(retrieved: list[str], reranked: list[str], answer: str = "gold answer") -> Trace:
    return Trace(
        query_id="t1",
        stages={},
        retrieved_ids=retrieved,
        reranked_ids=reranked,
        answer=answer,
        citations=reranked,
        cost=0.0,
        vector_ranks={r: i + 1 for i, r in enumerate(retrieved)},
        rerank_scores={r: 1.0 for r in reranked},
    )


GOOD = JudgeOutcome(verdict="correct", faithfulness=1.0)
BAD = JudgeOutcome(verdict="incorrect", faithfulness=0.5)


def cid(seq: int) -> str:
    return f"doc1-{seq:04d}"


class TestLabels:
    def test_pass(self):
        m = GoldMapping(chunk_ids={1}, fully_contained_in_single_chunk=True)
        res = classify(item(), m, trace([cid(1), cid(2)], [cid(1)]), GOOD, S)
        assert res.label == "PASS" and res.evidence["gold_chunk_ids"] == [1]

    def test_false_answer_unanswerable_answered(self):
        res = classify(
            item(type_="unanswerable"),
            GoldMapping(),
            trace([cid(1)], [cid(1)], answer="made up"),
            GOOD,
            S,
        )
        assert res.label == "FALSE_ANSWER"

    def test_abstain_ok(self):
        t = trace([cid(1)], [cid(1)], answer="")
        t.abstain_reason = "low_retrieval_confidence"
        res = classify(item(type_="unanswerable"), GoldMapping(), t, None, S)
        assert res.label == "ABSTAIN_OK"

    def test_abstain_wrong_gold_in_context(self):
        m = GoldMapping(chunk_ids={2}, fully_contained_in_single_chunk=True)
        # trace.answer unused; abstention is signaled via abstain_reason
        t = trace([cid(2), cid(3)], [cid(2)], answer="")
        t.abstain_reason = "low_retrieval_confidence"
        res = classify(item(), m, t, None, S)
        assert res.label == "ABSTAIN_WRONG"
        assert res.evidence["abstained"] is True

    def test_chunking_before_retrieval(self):
        # span split across chunks AND gold not retrieved -> CHUNKING wins (order of precedence)
        m = GoldMapping(
            chunk_ids={1, 2},
            fully_contained_in_single_chunk=False,
            spans_chunks=True,
            span_chunk_ids=[{1, 2}],
        )
        res = classify(item(), m, trace([cid(3)], [cid(3)]), BAD, S)
        assert res.label == "CHUNKING"
        assert res.evidence["split_spans"] == 1

    def test_chunking_when_contained_nowhere(self):
        m = GoldMapping(chunk_ids=set(), fully_contained_in_single_chunk=False)
        res = classify(item(), m, trace([cid(1)], [cid(1)]), BAD, S)
        assert res.label == "CHUNKING"

    def test_retrieval(self):
        # gold chunk fully contained but never retrieved
        m = GoldMapping(chunk_ids={7}, fully_contained_in_single_chunk=True)
        res = classify(item(), m, trace([cid(1), cid(2)], [cid(1)]), BAD, S)
        assert res.label == "RETRIEVAL"
        assert res.evidence["gold_retrieved_ranks"] == {}

    def test_ranking(self):
        # gold retrieved (rank 3) but cut by rerank_k=2... rerank_k=5 in settings; use retrieved
        # but reranked list missing gold
        m = GoldMapping(chunk_ids={3}, fully_contained_in_single_chunk=True)
        t = trace([cid(1), cid(2), cid(3)], [cid(1), cid(2)])
        res = classify(item(), m, t, BAD, S)
        assert res.label == "RANKING"
        assert res.evidence["gold_retrieved_ranks"] == {cid(3): 3}

    def test_generation(self):
        # gold in final context but wrong/unfaithful answer
        m = GoldMapping(chunk_ids={1}, fully_contained_in_single_chunk=True)
        res = classify(item(), m, trace([cid(1)], [cid(1)]), BAD, S)
        assert res.label == "GENERATION"
        assert res.evidence["verdict"] == "incorrect"

    def test_pass_overrides_chunking_when_answer_correct(self):
        # split span but answer correct + faithful -> PASS
        m = GoldMapping(
            chunk_ids={1, 2},
            fully_contained_in_single_chunk=False,
            spans_chunks=True,
            span_chunk_ids=[{1, 2}],
        )
        res = classify(item(), m, trace([cid(1), cid(2)], [cid(1)]), GOOD, S)
        assert res.label == "PASS"


class TestAbstainPrecedence:
    def test_abstain_with_gold_not_reranked_but_retrieved(self):
        # abstained, gold retrieved but lost in rerank -> ABSTAIN_WRONG (documented fallback)
        m = GoldMapping(chunk_ids={3}, fully_contained_in_single_chunk=True)
        t = trace([cid(3), cid(1)], [cid(1)], answer="")
        t.abstain_reason = "low_retrieval_confidence"
        res = classify(item(), m, t, None, S)
        assert res.label == "ABSTAIN_WRONG"

    def test_abstain_with_chunking_failure(self):
        m = GoldMapping(
            chunk_ids={1, 2},
            fully_contained_in_single_chunk=False,
            spans_chunks=True,
            span_chunk_ids=[{1, 2}],
        )
        t = trace([cid(3)], [cid(3)], answer="")
        t.abstain_reason = "low_retrieval_confidence"
        res = classify(item(), m, t, None, S)
        assert res.label == "CHUNKING"


class TestFlags:
    def test_reorder_chunking_after_retrieval(self):
        m = GoldMapping(
            chunk_ids={1, 2},
            fully_contained_in_single_chunk=False,
            spans_chunks=True,
            span_chunk_ids=[{1, 2}],
        )
        from tracerag.eval.failure import FailureConfig

        cfg = FailureConfig(chunking_before_retrieval=False)
        res = classify(item(), m, trace([cid(3)], [cid(3)]), BAD, S, flags=cfg)
        assert res.label == "RETRIEVAL"  # default order would say CHUNKING

    def test_default_matches_documented_order(self):
        m = GoldMapping(
            chunk_ids={1, 2},
            fully_contained_in_single_chunk=False,
            spans_chunks=True,
            span_chunk_ids=[{1, 2}],
        )
        res = classify(item(), m, trace([cid(3)], [cid(3)]), BAD, S)
        assert res.label == "CHUNKING"


class TestDeterminism:
    def test_same_inputs_same_output(self):
        m = GoldMapping(chunk_ids={3}, fully_contained_in_single_chunk=True)
        t = trace([cid(1), cid(2), cid(3)], [cid(1), cid(2)])
        r1 = classify(item(), m, t, BAD, S)
        r2 = classify(item(), m, t, BAD, S)
        assert r1 == r2


class TestBreakdown:
    def make_labels(self):
        from tracerag.eval.failure import FailureLabel

        def mk(lab: str, t: str, id_: str) -> "FailureLabel":
            return FailureLabel(label=lab, evidence={}, question_type=t, id=id_)

        return [
            mk("PASS", "factoid", "a"),
            mk("PASS", "factoid", "b"),
            mk("RETRIEVAL", "factoid", "c"),
            mk("PASS", "numeric", "d"),
            mk("FALSE_ANSWER", "unanswerable", "e"),
        ]

    def test_counts_and_percentages(self):
        b = breakdown(self.make_labels())
        assert b["overall"]["PASS"]["count"] == 3
        assert b["overall"]["PASS"]["pct"] == 60.0
        assert b["overall"]["RETRIEVAL"]["count"] == 1
        assert b["overall"]["RETRIEVAL"]["pct"] == 20.0
        assert b["by_type"]["factoid"]["PASS"]["count"] == 2
        assert b["by_type"]["factoid"]["PASS"]["pct"] == pytest_pct(2, 3)
        assert b["by_type"]["unanswerable"]["FALSE_ANSWER"]["pct"] == 100.0


def pytest_pct(c: int, n: int) -> float:
    return round(c / n * 100, 1)


class TestExport:
    def test_csv_columns_and_content(self, tmp_path):
        from tracerag.eval.failure import FailureLabel

        labels = [
            FailureLabel(
                label="RETRIEVAL",
                evidence={"gold_chunk_ids": [7]},
                question_type="factoid",
                id="q1",
                answer="wrong answer",
            ),
        ]
        items = [item()]
        path = tmp_path / "failures.csv"
        export_failures_csv(items, labels, str(path))
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        r = rows[0]
        assert r["question"] == "q?" and r["label"] == "RETRIEVAL"
        assert r["answer"] == "wrong answer"
        assert json.loads(r["evidence"]) == {"gold_chunk_ids": [7]}
