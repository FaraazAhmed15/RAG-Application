"""One-command evaluation: golden set -> pipeline -> metrics, failure labels, report.

Run from the project root with the venv active:

    # real retrieval models + local Ollama model for answers and judging
    python scripts/run_eval.py --ollama-model gemma3:4b

    # quick plumbing check with no model downloads (numbers are NOT meaningful)
    python scripts/run_eval.py --fake-models --smoke 5

Outputs (in --out-dir, default reports/eval):
    summary.json          all aggregates, per-type metrics, failure breakdown
    items.jsonl           one line per question (answer, ids, metrics, label)
    failure_breakdown.png bar chart of CHUNKING/RETRIEVAL/RANKING/GENERATION/PASS
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from tracerag.eval.golden import load_golden, stats, validate_golden
from tracerag.eval.judge import LLMJudge
from tracerag.eval.runner import EvalConfig, RunStore, run_eval
from tracerag.generation.llm import FakeLLM, OllamaLLM

DOC_SUFFIXES = {".md", ".txt"}


def load_documents(docs_dir: Path) -> dict[str, str]:
    docs = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted(docs_dir.iterdir())
        if p.suffix.lower() in DOC_SUFFIXES
    }
    if not docs:
        raise SystemExit(f"no .md/.txt documents found in {docs_dir}")
    return docs


def build_models(args: argparse.Namespace):
    if args.fake_models:
        from tracerag.index.embedder import FakeEmbedder
        from tracerag.retrieval.rerank import FakeReranker

        answer = FakeLLM(outputs=["Placeholder answer [1]."])
        judge_llm = FakeLLM(outputs=['{"claims": [{"text": "x", "supported": true}]}'])
        return FakeEmbedder(dim=32), FakeReranker(), answer, LLMJudge(judge_llm)

    from tracerag.index.embedder import SentenceTransformerEmbedder
    from tracerag.retrieval.rerank import CrossEncoderReranker

    answer = OllamaLLM(model=args.ollama_model, base_url=args.ollama_url, timeout_s=args.timeout)
    judge_model = args.judge_model or args.ollama_model
    judge_llm = OllamaLLM(model=judge_model, base_url=args.ollama_url, timeout_s=args.timeout)
    return SentenceTransformerEmbedder(), CrossEncoderReranker(), answer, LLMJudge(judge_llm)


_STOP = {
    "a", "an", "the", "of", "in", "on", "to", "and", "or", "is", "are", "was", "it", "its",
    "with", "for", "by", "as", "at", "be", "this", "that", "from", "per", "how", "does", "do",
}  # fmt: skip


def _terms(text: str) -> set[str]:
    text = re.sub(r"\[\d+\]", " ", text.lower())  # drop citation markers like [1]
    return {w for w in re.findall(r"[a-z0-9]+", text) if w not in _STOP}


def gold_term_recall(answer: str, gold: str) -> float:
    """Fraction of the gold answer's content words that appear in the answer.

    Deterministic cross-check on the LLM judge: it only measures coverage, not truth, so a
    low value means the answer is missing facts from the gold answer.
    """
    g = _terms(gold)
    return len(g & _terms(answer)) / len(g) if g else 0.0


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def per_type_metrics(items, extra: dict[str, float]) -> dict[str, dict[str, float]]:
    buckets: dict[str, list] = defaultdict(list)
    for it in items:
        buckets["ALL"].append(it)
        buckets[it.question_type].append(it)
    out: dict[str, dict[str, float]] = {}
    for qtype, group in buckets.items():
        row: dict[str, float] = {"n": float(len(group))}
        keys = sorted({k for it in group for k in it.metrics})
        for k in keys:
            row[k] = round(mean([it.metrics[k] for it in group if k in it.metrics]), 4)
        row["gold_term_recall"] = round(mean([extra[it.question_id] for it in group]), 4)
        faith = [it.faithfulness for it in group if it.faithfulness is not None]
        if faith:
            row["faithfulness"] = round(mean(faith), 4)
        row["abstain_rate"] = round(mean([1.0 if it.abstained else 0.0 for it in group]), 4)
        row["latency_ms_mean"] = round(mean([it.latency_ms for it in group]), 1)
        out[qtype] = row
    return out


def print_table(by_type: dict[str, dict[str, float]]) -> None:
    cols = ["n", "recall@1", "recall@5", "recall@10", "mrr", "ndcg@10", "faithfulness"]
    cols += ["gold_term_recall", "abstain_rate", "latency_ms_mean"]
    print("\n{:<14}".format("type") + "".join(f"{c:>18}" for c in cols))
    for qtype, row in sorted(by_type.items(), key=lambda kv: (kv[0] != "ALL", kv[0])):
        cells = []
        for c in cols:
            v = row.get(c)
            cells.append(
                f"{'-':>18}" if v is None else f"{v:>18.3f}" if c != "n" else f"{int(v):>18}"
            )
        print(f"{qtype:<14}" + "".join(cells))


def write_chart(breakdown: Counter, path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    labels = ["PASS", "CHUNKING", "RETRIEVAL", "RANKING", "GENERATION"]
    values = [breakdown.get(label, 0) for label in labels]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(labels, values, color=["#2e7d32", "#f9a825", "#c62828", "#ef6c00", "#6a1b9a"])
    ax.set_ylabel("questions")
    ax.set_title("Where answers succeed or fail")
    for i, v in enumerate(values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run the golden-set evaluation end to end.")
    p.add_argument("--golden", default="data/golden/golden.jsonl")
    p.add_argument("--docs-dir", default="data/loadtest_docs", help="folder with the source docs")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--mode", default="hybrid", choices=["vector", "bm25", "hybrid"])
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--ef-search", type=int, default=50)
    p.add_argument("--chunk-size", type=int, default=512)
    p.add_argument("--smoke", type=int, default=None, help="only the first N questions")
    p.add_argument("--fake-models", action="store_true", help="plumbing check, no downloads")
    p.add_argument("--ollama-model", default="gemma3:4b")
    p.add_argument("--judge-model", default=None, help="default: same as --ollama-model")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("--out-dir", default=None, help="default: reports/eval/<tag>")
    p.add_argument("--work-dir", default=None, help="default: eval_work/<tag>")
    args = p.parse_args(argv)

    # Cached answers are keyed by config + question, NOT by model, so every model gets its own
    # folders. Sharing one folder would silently serve one model's answers as another's.
    tag = "fake" if args.fake_models else args.ollama_model.replace(":", "_").replace("/", "_")
    if args.judge_model and not args.fake_models:
        tag += "__judge_" + args.judge_model.replace(":", "_").replace("/", "_")
    out_dir = Path(args.out_dir or f"reports/eval/{tag}")
    work_dir = Path(args.work_dir or f"eval_work/{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    documents = load_documents(Path(args.docs_dir))
    items = load_golden(args.golden, split=args.split)
    if not items:
        raise SystemExit(f"no items for split={args.split!r} in {args.golden}")

    problems = validate_golden(items, documents)
    if problems:
        print("GOLDEN SET PROBLEMS (fix these first):")
        for line in problems:
            print("  -", line)
        return 2

    st = stats(items)
    print(f"golden set: {len(items)} questions, by type {st['by_type']}")
    n_unans = st["by_type"].get("unanswerable", 0)
    if len(items) < 50 or n_unans == 0:
        print(
            "WARNING: the spec asks for 50-100 hand-verified questions including ~10% "
            "unanswerable. Treat these numbers as a smoke test, not a result."
        )

    embedder, reranker, llm, judge = build_models(args)
    config = EvalConfig(
        chunk_size=args.chunk_size,
        mode=args.mode,
        rerank=not args.no_rerank,
        ef_search=args.ef_search,
    )
    check_items = items[: args.smoke] if args.smoke else items
    cache = RunStore(str(work_dir / "eval_runs.db"))
    cached = sum(
        1 for it in check_items if cache.load_item(config.config_hash(), args.split, it.id)
    )
    if cached:
        print(
            f"NOTE: {cached}/{len(check_items)} questions were already answered in {work_dir} "
            f"and will be reused, not recomputed. Delete that folder to recompute."
        )
    run = run_eval(
        config,
        args.split,
        items,
        documents,
        embedder=embedder,
        reranker=reranker,
        llm=llm,
        judge=judge,
        index_dir=str(work_dir / "indexes"),
        db_path=str(work_dir / "eval_runs.db"),
        smoke_n=args.smoke,
    )

    gold_answers = {it.id: it.answer for it in items}
    term_recall = {
        it.question_id: gold_term_recall(it.answer, gold_answers.get(it.question_id, ""))
        for it in run.items
    }
    by_type = per_type_metrics(run.items, term_recall)
    print_table(by_type)
    breakdown = Counter(it.failure_label for it in run.items)
    print("\nfailure breakdown:", dict(breakdown))
    print("abstention:", run.aggregates.get("abstention"))
    print("p95 retrieval ms:", round(float(run.aggregates.get("p95_retrieval_ms", 0.0)), 1))
    if judge.parse_failures:
        print(f"judge parse failures: {judge.parse_failures} (small models often break JSON)")

    summary = {
        "run_id": run.run_id,
        "config": config.__dict__,
        "config_hash": run.config_hash,
        "index_version": run.index_version,
        "split": args.split,
        "models": "fake" if args.fake_models else {"llm": args.ollama_model},
        "n_questions": len(run.items),
        "by_type": by_type,
        "failure_breakdown": dict(breakdown),
        "aggregates": run.aggregates,
        "judge_parse_failures": judge.parse_failures,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out_dir / "items.jsonl", "w", encoding="utf-8") as f:
        for it in run.items:
            f.write(
                json.dumps(
                    {
                        "id": it.question_id,
                        "type": it.question_type,
                        "question": it.question,
                        "answer": it.answer,
                        "abstained": it.abstained,
                        "failure_label": it.failure_label,
                        "metrics": it.metrics,
                        "faithfulness": it.faithfulness,
                        "verdict": it.verdict,
                        "gold_term_recall": round(term_recall[it.question_id], 4),
                        "gold_chunk_ids": it.gold_chunk_ids,
                        "top_retrieved_ids": it.retrieved_ids[:10],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    chart_ok = write_chart(breakdown, out_dir / "failure_breakdown.png")
    print(
        f"\nwrote {out_dir}/summary.json, items.jsonl"
        + (", failure_breakdown.png" if chart_ok else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
