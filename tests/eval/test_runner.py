"""Tests for the eval runner (Phase 4D): end-to-end on fakes, resumability, guards."""

import json
import logging

import pytest

from tracerag.eval.golden import GoldenEvidence, GoldenItem, load_golden
from tracerag.eval.judge import LLMJudge
from tracerag.eval.runner import EvalConfig, RunStore, run_eval
from tracerag.generation.llm import FakeLLM
from tracerag.index.embedder import FakeEmbedder
from tracerag.retrieval.rerank import FakeReranker

DOC_A = (
    "Paris is the capital of France. The Eiffel Tower is in Paris. "
    "France is in Europe. Berlin is the capital of Germany."
)
DOC_B = "The fox runs fast in the forest. Dogs are loyal animals."
DOCUMENTS = {"a.md": DOC_A, "b.md": DOC_B}

CLAIMS_OK = '{"claims": [{"text": "x", "supported": true}]}'


def golden_items() -> list[GoldenItem]:
    return [
        GoldenItem(
            id="q1",
            question="What is the capital of France?",
            answer="Paris",
            type="factoid",
            split="dev",
            evidence=[GoldenEvidence("a.md", 0, 31, "Paris is the capital of France.")],
        ),
        GoldenItem(
            id="q2",
            question="Where is the Eiffel Tower?",
            answer="Paris",
            type="factoid",
            split="dev",
            evidence=[GoldenEvidence("a.md", 32, 64, "The Eiffel Tower is in Paris.")],
        ),
        GoldenItem(
            id="q3",
            question="What animal is loyal?",
            answer="Dogs",
            type="factoid",
            split="dev",
            evidence=[GoldenEvidence("b.md", 33, 56, "Dogs are loyal animals.")],
        ),
        GoldenItem(
            id="q4",
            question="How fast is the fox?",
            answer="fast",
            type="numeric",
            split="dev",
            evidence=[GoldenEvidence("b.md", 0, 32, "The fox runs fast in the forest.")],
        ),
        GoldenItem(
            id="q5",
            question="What is the capital of Atlantis?",
            answer="",
            type="unanswerable",
            split="dev",
            evidence=[],
        ),
    ]


def run_cfg(**kw) -> EvalConfig:
    base = dict(chunk_size=400, chunk_overlap=0)
    base.update(kw)
    return EvalConfig(**base)


def make_deps():
    answer_llm = FakeLLM(
        outputs=["Paris is the capital of France [1]."], tokens_in=10, tokens_out=5
    )
    judge_llm = FakeLLM(outputs=[CLAIMS_OK])
    judge = LLMJudge(judge_llm)
    return answer_llm, judge


class TestEndToEnd:
    def test_five_items_aggregates_and_persist(self, tmp_path):
        answer_llm, judge = make_deps()
        db = str(tmp_path / "runs.db")
        run = run_eval(
            run_cfg(),
            "dev",
            golden_items(),
            DOCUMENTS,
            embedder=FakeEmbedder(dim=16),
            reranker=FakeReranker(),
            llm=answer_llm,
            judge=judge,
            index_dir=str(tmp_path / "idx"),
            db_path=db,
        )
        assert len(run.items) == 5
        assert {r.question_id for r in run.items} == {"q1", "q2", "q3", "q4", "q5"}
        for r in run.items:
            assert r.metrics["recall@10"] in (0.0, 0.5, 1.0) or r.metrics["recall@10"] >= 0
        assert "recall@10" in run.aggregates and "ci95_lo" in run.aggregates["recall@10"]
        assert "faithfulness" in run.aggregates
        assert "failure_breakdown" in run.aggregates
        assert "p95_retrieval_ms" in run.aggregates
        assert run.config_hash == run_cfg().config_hash()
        assert run.index_version
        # persisted
        store = RunStore(db)
        rows = store.list_runs()
        assert len(rows) == 1 and rows[0]["config_hash"] == run.config_hash

    def test_metrics_and_failure_labels_present(self, tmp_path):
        answer_llm, judge = make_deps()
        run = run_eval(
            run_cfg(),
            "dev",
            golden_items(),
            DOCUMENTS,
            embedder=FakeEmbedder(dim=16),
            reranker=FakeReranker(),
            llm=answer_llm,
            judge=judge,
            index_dir=str(tmp_path / "idx"),
            db_path=str(tmp_path / "runs.db"),
        )
        by_id = {r.question_id: r for r in run.items}
        # unanswerable item answered by the (dumb) fake LLM -> FALSE_ANSWER
        assert by_id["q5"].failure_label == "FALSE_ANSWER"
        assert set(by_id["q1"].metrics) >= {"recall@1", "recall@5", "recall@10", "mrr", "ndcg@10"}


class TestResumable:
    def test_second_run_skips_completed_questions(self, tmp_path):
        answer_llm, judge = make_deps()
        common = dict(
            embedder=FakeEmbedder(dim=16),
            reranker=FakeReranker(),
            index_dir=str(tmp_path / "idx"),
            db_path=str(tmp_path / "runs.db"),
        )
        run1 = run_eval(
            run_cfg(), "dev", golden_items(), DOCUMENTS, llm=answer_llm, judge=judge, **common
        )
        n_prompts = len(answer_llm.prompts)
        # same config hash: all questions already completed -> no new LLM calls
        run2 = run_eval(
            run_cfg(), "dev", golden_items(), DOCUMENTS, llm=answer_llm, judge=judge, **common
        )
        assert len(run2.items) == 5
        assert len(answer_llm.prompts) == n_prompts
        assert len(answer_llm.outputs) >= 1  # served from item cache
        assert run2.items[0].answer == run1.items[0].answer

    def test_item_cache_keyed_by_config_hash(self, tmp_path):
        answer_llm, judge = make_deps()
        common = dict(
            embedder=FakeEmbedder(dim=16),
            reranker=FakeReranker(),
            index_dir=str(tmp_path / "idx"),
            db_path=str(tmp_path / "runs.db"),
        )
        run_eval(
            run_cfg(), "dev", golden_items()[:2], DOCUMENTS, llm=answer_llm, judge=judge, **common
        )
        n = len(answer_llm.prompts)
        run_eval(
            run_cfg(chunk_size=1024),
            "dev",
            golden_items()[:2],
            DOCUMENTS,
            llm=answer_llm,
            judge=judge,
            **common,
        )
        assert len(answer_llm.prompts) == n + 2  # new config -> re-run


class TestChunkingIsolation:
    def test_different_chunk_size_gets_separate_index_and_gold(self, tmp_path):
        answer_llm, judge = make_deps()
        common = dict(
            embedder=FakeEmbedder(dim=16),
            reranker=FakeReranker(),
            llm=answer_llm,
            judge=judge,
            index_dir=str(tmp_path / "idx"),
            db_path=str(tmp_path / "runs.db"),
        )
        run_big = run_eval(run_cfg(chunk_size=400), "dev", golden_items(), DOCUMENTS, **common)
        run_small = run_eval(run_cfg(chunk_size=15), "dev", golden_items(), DOCUMENTS, **common)
        assert run_big.index_dir != run_small.index_dir  # never overwrites the other config
        assert run_big.config_hash != run_small.config_hash
        gold_big = {r.question_id: r.gold_chunk_ids for r in run_big.items}
        gold_small = {r.question_id: r.gold_chunk_ids for r in run_small.items}
        assert gold_big != gold_small  # gold mappings recomputed for the new chunking
        import os

        assert os.path.isdir(run_big.index_dir) and os.path.isdir(run_small.index_dir)


class TestSplitProtection:
    def test_refuse_tuned_on_test(self, tmp_path):
        answer_llm, judge = make_deps()
        with pytest.raises(ValueError, match="tuned_on_test"):
            run_eval(
                run_cfg(tuned_on_test=True),
                "test",
                golden_items(),
                DOCUMENTS,
                embedder=FakeEmbedder(dim=16),
                reranker=FakeReranker(),
                llm=answer_llm,
                judge=judge,
                index_dir=str(tmp_path / "idx"),
                db_path=str(tmp_path / "runs.db"),
            )

    def test_warn_on_repeated_test_runs(self, tmp_path, caplog):
        answer_llm, judge = make_deps()
        common = dict(
            embedder=FakeEmbedder(dim=16),
            reranker=FakeReranker(),
            llm=answer_llm,
            judge=judge,
            index_dir=str(tmp_path / "idx"),
            db_path=str(tmp_path / "runs.db"),
        )
        items = golden_items()[:1]
        run_eval(run_cfg(), "test", items, DOCUMENTS, **common)
        with caplog.at_level(logging.WARNING):
            run_eval(run_cfg(), "test", items, DOCUMENTS, **common)
        assert any(
            "test" in r.message.lower() and "more than once" in r.message.lower()
            for r in caplog.records
        )


class TestRunStore:
    def test_accept_and_latest_baseline(self, tmp_path):
        db = RunStore(str(tmp_path / "runs.db"))
        run = {
            "run_id": "r1",
            "config_hash": "h1",
            "split": "dev",
            "index_version": "v1",
            "git_commit": "",
            "config_json": "{}",
            "timestamp": "t",
            "aggregates": {"recall@10": {"mean": 0.8}},
        }
        db.save_run(run)
        assert db.latest_accepted() is None
        db.accept("r1")
        base = db.latest_accepted()
        assert base is not None and base["aggregates"]["recall@10"]["mean"] == 0.8

    def test_golden_loader_integration(self, tmp_path):
        p = tmp_path / "golden.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for it in golden_items():
                rec = {
                    "id": it.id,
                    "question": it.question,
                    "answer": it.answer,
                    "type": it.type,
                    "split": it.split,
                    "evidence": [vars(e) for e in it.evidence],
                }
                f.write(json.dumps(rec) + "\n")
        assert len(load_golden(str(p), split="dev")) == 5
