"""Tests for the LLM judge (Phase 4B): parsing, caching, agreement. All via FakeLLM."""

import csv
import json

from tracerag.eval.judge import LLMJudge, compute_agreement, export_for_review
from tracerag.generation.llm import FakeLLM

JUDGE_FAITH = json.dumps(
    {
        "claims": [
            {"text": "RRF fuses rankings.", "supported": True},
            {"text": "The moon is cheese.", "supported": False},
        ]
    }
)
JUDGE_CORRECT = json.dumps({"verdict": "correct", "reason": "matches gold"})


class TestFaithfulness:
    def test_score_and_labels(self):
        llm = FakeLLM([JUDGE_FAITH])
        j = LLMJudge(llm)
        res = j.faithfulness("RRF fuses rankings. The moon is cheese.", cited_chunks=[])
        assert res.score == 0.5
        assert [c.supported for c in res.claims] == [True, False]
        assert [c.text for c in res.claims] == ["RRF fuses rankings.", "The moon is cheese."]

    def test_empty_claims_is_zero(self):
        j = LLMJudge(FakeLLM(['{"claims": []}']))
        assert j.faithfulness("answer", []).score == 0.0


class TestCorrectness:
    def test_verdict_and_reason(self):
        j = LLMJudge(FakeLLM([JUDGE_CORRECT]))
        v = j.correctness("q?", "answer", "gold")
        assert v.verdict == "correct" and v.reason == "matches gold"


class TestParsing:
    def test_clean_and_fenced(self):
        j = LLMJudge(FakeLLM([JUDGE_CORRECT, "```json\n" + JUDGE_CORRECT + "\n```"]))
        assert j.correctness("q", "a", "g").verdict == "correct"
        assert j.correctness("q", "a", "g").verdict == "correct"  # fenced tolerated
        assert j.parse_failures == 0

    def test_leading_text_tolerated(self):
        out = "Sure! Here is my judgment: " + JUDGE_CORRECT
        j = LLMJudge(FakeLLM([out]))
        assert j.correctness("q", "a", "g").verdict == "correct"

    def test_malformed_recorded_not_raised(self):
        j = LLMJudge(FakeLLM(["not json at all", '{"verdict": "correct"']))
        assert j.correctness("q", "a", "g") is None
        assert j.correctness("q", "a", "g") is None  # unbalanced braces
        assert j.parse_failures == 2


class TestCache:
    def test_cache_hit_skips_llm(self, tmp_path):
        llm = FakeLLM([JUDGE_CORRECT])
        j = LLMJudge(llm, cache_dir=str(tmp_path))
        v1 = j.correctness("same q", "same a", "same gold")
        v2 = LLMJudge(llm, cache_dir=str(tmp_path)).correctness("same q", "same a", "same gold")
        assert v1 == v2
        assert len(llm.prompts) == 1  # second call served from disk cache

    def test_no_cache_dir_calls_every_time(self):
        llm = FakeLLM([JUDGE_CORRECT, JUDGE_CORRECT])
        j = LLMJudge(llm)
        j.correctness("q", "a", "g")
        j.correctness("q", "a", "g")
        assert len(llm.prompts) == 2


class TestExportAndAgreement:
    def make_results(self):
        return [
            {
                "id": f"q{i}",
                "question": f"q{i}?",
                "answer": f"a{i}",
                "gold_answer": f"g{i}",
                "judge_label": "correct" if i % 2 == 0 else "incorrect",
                "reason": "r",
            }
            for i in range(6)
        ]

    def test_export_samples_seeded_csv(self, tmp_path):
        path = tmp_path / "review.csv"
        results = self.make_results()
        export_for_review(results, 4, str(path), seed=42)
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 4
        # deterministic sample
        path2 = tmp_path / "review2.csv"
        export_for_review(results, 4, str(path2), seed=42)
        with open(path2, newline="", encoding="utf-8") as f:
            assert [r["id"] for r in csv.DictReader(f)] == [r["id"] for r in rows]
        assert "my_label" in rows[0] and rows[0]["my_label"] == ""

    def test_agreement_and_kappa_hand_computed(self, tmp_path):
        path = tmp_path / "labels.csv"
        # 4 items: judge [A, A, B, B], human [A, B, B, B] -> po=0.75, pe=0.5, kappa=0.5
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["id", "judge_label", "my_label"])
            w.writeheader()
            for jd, mine in zip(["A", "A", "B", "B"], ["A", "B", "B", "B"], strict=True):
                w.writerow({"id": "x", "judge_label": jd, "my_label": mine})
        res = compute_agreement(str(path))
        assert res["agreement"] == 0.75
        assert res["kappa"] == 0.5

    def test_perfect_agreement_kappa_1(self, tmp_path):
        path = tmp_path / "labels.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["id", "judge_label", "my_label"])
            w.writeheader()
            for jd in ["correct", "incorrect", "partially"]:
                w.writerow({"id": "x", "judge_label": jd, "my_label": jd})
        assert compute_agreement(str(path))["kappa"] == 1.0
