"""Query pool helpers for the load tests (pure functions; unit-tested).

Pool source: the golden dev split (data/golden/golden.jsonl, ``split: dev``).
A variation generator produces lightly rephrased questions so the LRU answer
cache is not hit on every request (ColdUser); WarmUser repeats a small pool
verbatim so the cache is hit.
"""

from __future__ import annotations

import hashlib
import json
import random

# Default places the golden file lives (eval loader uses data/golden/golden.jsonl).
GOLDEN_CANDIDATES = ("data/golden/golden.jsonl", "data/golden.jsonl")

# Light, semantic-preserving wrappers. Combinatorially ~8x8x8 = 512 variants
# per base question, far more requests than one 3-minute cell produces.
PREFIXES = (
    "briefly",
    "quickly tell me",
    "please explain",
    "in short",
    "help me with",
    "to be clear, answer",
    "look up",
    "summarize",
)
SUFFIXES = (
    "in one sentence.",
    "as precisely as you can.",
    "based on the provided documents.",
    "and cite the source.",
    "for a beginner.",
    "in plain words.",
    "with the key detail.",
    "no extra commentary.",
)
FILLERS = ("", " again", " once more", " exactly", " now", " please", " today", " if possible")


def seed_offset(records_path: str) -> int:
    """Deterministic per-cell seed offset for ColdUser variants.

    The variant counter restarts at 0 in every locust process; without an
    offset each cell's first requests re-ask earlier cells' questions, so
    "cold" cells progressively hit the answer cache (49/95 hits observed in
    one cold cell before this fix). Hashing the records path gives every
    measured cell its own deterministic seed window; warmup runs (empty path)
    share one window the measured runs never revisit.
    """
    return int(hashlib.sha256(records_path.encode()).hexdigest()[:8], 16) % 512_000


def load_dev_questions(path: str) -> list[str]:
    """Deduped questions from the golden dev split, in file order.

    Raises FileNotFoundError with a hint if the golden file is missing (it is
    generated via `python -m tracerag.eval.golden add`, not committed).
    """
    items: list[str] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
            if raw.get("split") == "dev" and raw.get("question"):
                q = str(raw["question"]).strip()
                if q not in items:
                    items.append(q)
    if not items:
        raise ValueError(f"{path}: no questions with split=dev; add dev items to the golden set")
    return items


def find_golden() -> str:
    """First existing golden candidate path, or the primary candidate for the
    error message."""
    for path in GOLDEN_CANDIDATES:
        try:
            with open(path):
                return path
        except OSError:
            continue
    raise FileNotFoundError(
        f"golden file not found (looked in {', '.join(GOLDEN_CANDIDATES)}); "
        "create dev questions via `python -m tracerag.eval.golden add`"
    )


def vary_question(question: str, seed: int) -> str:
    """Lightly vary ``question``; deterministic for the same seed.

    Prefix + filler + suffix wrappers keep the meaning (and thus retrieval)
    intact while changing the exact cache key. Determinism lets tests assert
    reproducibility and lets ColdUser derive one variant per seed.
    """
    rng = random.Random(seed)
    prefix = rng.choice(PREFIXES)
    filler = rng.choice(FILLERS)
    suffix = rng.choice(SUFFIXES)
    core = question.rstrip("?.! ")
    return f"{prefix}: {core}{filler}? {suffix}"
