"""Tests for retrieval/answer metrics (Phase 4B). Pure functions, hand-computed."""

import pytest

from tracerag.eval.metrics import (
    abstention_metrics,
    aggregate,
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    numeric_match,
    paired_bootstrap_diff,
    recall_at_k,
    text_match,
)

RANKED = ["c3", "c7", "c1", "c9", "c2", "c5", "c8", "c4", "c6", "c10"]
GOLD = {"c2", "c1"}


class TestRecall:
    def test_fraction_of_gold_retrieved(self):
        # top-5 contains c1 and c2 -> both gold chunks retrieved
        assert recall_at_k(RANKED, GOLD, 5) == 1.0
        # top-3 contains only c1 -> half of the two gold chunks
        assert recall_at_k(RANKED, GOLD, 3) == 0.5

    def test_multi_chunk_gold_is_fraction(self):
        assert recall_at_k(["a", "b"], {"a", "b", "c", "d"}, 10) == 0.5

    def test_no_gold_is_zero(self):
        assert recall_at_k(RANKED, set(), 10) == 0.0

    def test_k_larger_than_list(self):
        assert recall_at_k(["c1"], {"c1"}, 10) == 1.0
        assert recall_at_k([], {"c1"}, 5) == 0.0


class TestHitRate:
    def test_binary(self):
        assert hit_rate_at_k(RANKED, GOLD, 3) == 1.0  # c1 at rank 3
        assert hit_rate_at_k(RANKED, GOLD, 2) == 0.0
        assert hit_rate_at_k(RANKED, set(), 5) == 0.0
        assert hit_rate_at_k(["x"], {"x"}, 100) == 1.0


class TestMRR:
    def test_first_hit_reciprocal_rank(self):
        assert mrr(RANKED, GOLD) == 1 / 3  # c1 at rank 3
        assert mrr(["z", "c2", "c1"], GOLD) == 1 / 2

    def test_no_hit_and_empty(self):
        assert mrr(["z", "y"], GOLD) == 0.0
        assert mrr([], GOLD) == 0.0
        assert mrr(["c1"], set()) == 0.0


class TestNDCG:
    def test_perfect_ranking(self):
        # both gold at ranks 1-2 -> DCG == IDCG -> 1.0
        assert ndcg_at_k(["c1", "c2", "z"], GOLD, 3) == pytest.approx(1.0)

    def test_discounted(self):
        # c1 at rank 1, c2 at rank 3: DCG = 1 + 1/log2(4); IDCG = 1 + 1/log2(3)
        import math

        dcg = 1 + 1 / math.log2(4)
        idcg = 1 + 1 / math.log2(3)
        assert ndcg_at_k(["c1", "z", "c2"], GOLD, 3) == pytest.approx(dcg / idcg)

    def test_no_gold_and_k_cutoff(self):
        assert ndcg_at_k(RANKED, set(), 5) == 0.0
        assert ndcg_at_k(["z", "c1"], GOLD, 1) == 0.0  # c1 beyond cutoff


class TestAbstention:
    def test_hand_computed(self):
        # (is_unanswerable, abstained)
        results = [
            (True, True),  # TP
            (True, True),  # TP
            (True, False),  # FN
            (False, True),  # FP
            (False, False),
            (False, False),
        ]
        m = abstention_metrics(results)
        assert m["precision"] == pytest.approx(2 / 3)
        assert m["recall"] == pytest.approx(2 / 3)
        assert m["false_abstain_rate"] == pytest.approx(1 / 3)

    def test_edge_cases(self):
        # no unanswerable: recall defined as 1.0 (nothing to abstain on)
        m = abstention_metrics([(False, False), (False, True)])
        assert m["recall"] == 1.0 and m["precision"] == 0.0
        # perfect
        m2 = abstention_metrics([(True, True), (False, False)])
        assert m2 == {"precision": 1.0, "recall": 1.0, "false_abstain_rate": 0.0}


class TestMatches:
    def test_numeric_match(self):
        assert numeric_match("about 42 units", "42") is True
        assert numeric_match("41.8", "42", rel_tol=0.05) is True
        assert numeric_match("39", "42", rel_tol=0.05) is False
        assert numeric_match("no numbers", "42") is False

    def test_text_match(self):
        assert text_match("TraceRAG Engine", "tracerag engine") is True  # exact (normalized)
        assert text_match("The answer is tracerag engine, yes.", "tracerag engine") is True
        assert text_match("something else", "tracerag") is False
        assert text_match("", "x") is False


class TestAggregate:
    def test_means_per_group(self):
        scores = [1.0, 0.0, 0.5, 1.0]
        groups = ["factoid", "factoid", "numeric", "numeric"]
        agg = aggregate(scores, groups)
        assert agg["factoid"]["mean"] == 0.5
        assert agg["numeric"]["mean"] == 0.75
        assert "all" not in agg

    def test_without_groups(self):
        agg = aggregate([0.2, 0.4, 0.6])
        assert agg["all"]["mean"] == pytest.approx(0.4)

    def test_bootstrap_deterministic_and_narrowing(self):
        import random

        rng = random.Random(7)
        big = [rng.random() for _ in range(500)]
        a1 = aggregate(big, seed=123)["all"]
        a2 = aggregate(big, seed=123)["all"]
        assert (a1["ci95_lo"], a1["ci95_hi"]) == (a2["ci95_lo"], a2["ci95_hi"])
        small = aggregate(big[:10], seed=123)["all"]
        w_small = small["ci95_hi"] - small["ci95_lo"]
        w_big = a1["ci95_hi"] - a1["ci95_lo"]
        assert w_big < w_small  # more data -> narrower CI


class TestPairedBootstrap:
    def test_mean_diff_and_ci(self):
        a = [0.9, 0.8, 0.7, 0.9, 0.8] * 4
        b = [0.5, 0.4, 0.3, 0.5, 0.4] * 4
        r = paired_bootstrap_diff(a, b, seed=1)
        assert r["mean_diff"] == pytest.approx(0.4)
        assert r["ci95_lo"] > 0.3 and r["ci95_hi"] < 0.5  # clearly better config
        # deterministic for same seed
        assert paired_bootstrap_diff(a, b, seed=1) == r
