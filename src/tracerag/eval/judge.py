"""LLM judge (Phase 4B): faithfulness + correctness labels over the existing LLM protocol.

Uses a SEPARATE LLM instance from the answering LLM. Strict-JSON prompts with a tolerant
parser (strips code fences / leading text, extracts the outermost JSON object); malformed
outputs are recorded in `parse_failures` instead of crashing. Results are cached on disk
keyed by sha256(prompt) so reruns are free and deterministic.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from tracerag.interfaces import LLM

VERDICTS = ("correct", "partially", "incorrect")
EXPORT_COLUMNS = ("id", "question", "answer", "gold_answer", "judge_label", "reason", "my_label")

FAITHFULNESS_PROMPT = """You are a strict grader. Split the ANSWER into independent factual
claims, then label each claim supported if it is directly backed by the CONTEXT below,
unsupported otherwise. Ignore stylistic issues.

CONTEXT:
{context}

ANSWER:
{answer}

Reply with ONLY this JSON:
{{"claims": [{{"text": "<claim>", "supported": true|false}}]}}"""

CORRECTNESS_PROMPT = """You are a strict grader. Compare the ANSWER to the GOLD answer for the
QUESTION.
Verdicts: "correct" (same key fact(s)), "partially" (right topic, wrong/incomplete key
fact), "incorrect" (wrong or contradicts gold).

QUESTION: {question}
GOLD: {gold}
ANSWER: {answer}

Reply with ONLY this JSON:
{{"verdict": "correct|partially|incorrect", "reason": "<max 20 words>"}}"""


@dataclass
class ClaimLabel:
    text: str
    supported: bool


@dataclass
class FaithfulnessResult:
    score: float  # supported / total; 0.0 when no claims
    claims: list[ClaimLabel]


@dataclass
class CorrectnessResult:
    verdict: str  # correct | partially | incorrect
    reason: str


def extract_json(text: str) -> dict[str, object] | None:
    """Tolerant strict-JSON extraction: strips fences/leading text, finds the outermost
    object. Returns None if no valid JSON object can be recovered."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", t, re.DOTALL)
    if m:
        t = m.group(1).strip()
    start = t.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(t)):
        if t[i] == "{":
            depth += 1
        elif t[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(t[start : i + 1])
                except json.JSONDecodeError:
                    return None
                return obj if isinstance(obj, dict) else None
    return None


class LLMJudge:
    """Grader LLM over the LLM protocol; pass a dedicated instance, not the answering LLM."""

    def __init__(self, llm: LLM, cache_dir: str | None = None):
        self.llm = llm
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.parse_failures = 0

    def _complete(self, prompt: str) -> dict[str, object] | None:
        cache_file = None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            cache_file = self.cache_dir / f"{key}.json"
            if cache_file.exists():
                cached: dict[str, object] = json.loads(cache_file.read_text(encoding="utf-8"))
                return cached
        obj = extract_json(self.llm.generate(prompt).text)
        if obj is None:
            self.parse_failures += 1
            return None
        if cache_file is not None:
            cache_file.write_text(json.dumps(obj), encoding="utf-8")
        return obj

    def faithfulness(self, answer: str, cited_chunks: list[str]) -> FaithfulnessResult:
        """Score = supported claims / total claims; per-claim labels returned for inspection."""
        context = "\n\n".join(cited_chunks) if cited_chunks else "(no context)"
        obj = self._complete(FAITHFULNESS_PROMPT.format(context=context, answer=answer))
        if obj is None:
            return FaithfulnessResult(score=0.0, claims=[])
        raw_claims = obj.get("claims", [])
        claims: list[ClaimLabel] = []
        if isinstance(raw_claims, list):
            for c in raw_claims:
                if isinstance(c, dict):
                    claims.append(
                        ClaimLabel(text=str(c.get("text", "")), supported=bool(c.get("supported")))
                    )
        score = sum(c.supported for c in claims) / len(claims) if claims else 0.0
        return FaithfulnessResult(score=score, claims=claims)

    def correctness(self, question: str, answer: str, gold_answer: str) -> CorrectnessResult | None:
        """correct / partially / incorrect verdict with a short reason; None on parse failure."""
        obj = self._complete(
            CORRECTNESS_PROMPT.format(question=question, gold=gold_answer, answer=answer)
        )
        if obj is None:
            return None
        verdict = obj.get("verdict")
        if verdict not in VERDICTS:
            return None
        return CorrectnessResult(verdict=str(verdict), reason=str(obj.get("reason", "")))


def export_for_review(results: list[dict[str, object]], n: int, path: str, seed: int = 0) -> None:
    """Write a seeded random sample of n judge decisions to CSV with a blank my_label
    column for hand annotation."""
    sample = random.Random(seed).sample(results, min(n, len(results)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(EXPORT_COLUMNS), extrasaction="ignore")
        w.writeheader()
        for r in sample:
            row = {c: r.get(c, "") for c in EXPORT_COLUMNS}
            row["my_label"] = ""
            w.writerow(row)


def compute_agreement(csv_path: str) -> dict[str, float]:
    """Percent agreement and Cohen's kappa between my_label (human) and judge_label.

    Rows with an empty my_label are skipped.
    """
    judge: list[str] = []
    human: list[str] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mine = (row.get("my_label") or "").strip()
            jd = (row.get("judge_label") or "").strip()
            if mine and jd:
                judge.append(jd)
                human.append(mine)
    if not judge:
        raise ValueError("no annotated rows in CSV")
    n = len(judge)
    agree = sum(1 for a, b in zip(judge, human, strict=True) if a == b) / n
    labels = sorted(set(judge) | set(human))
    pe = 0.0
    for lab in labels:
        pe += (judge.count(lab) / n) * (human.count(lab) / n)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else 1.0
    return {"agreement": agree, "kappa": kappa}
