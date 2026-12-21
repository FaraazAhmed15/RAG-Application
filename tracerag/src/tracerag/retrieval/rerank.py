"""Rerankers behind the Reranker protocol (retrieval/rerank.py)."""

from typing import Any

from tracerag.types import Chunk


class NoOpReranker:
    """Keeps the input order; for ablations and tests."""

    def rerank(self, query: str, cands: list[Chunk], k: int) -> list[tuple[Chunk, float]]:
        return [(c, 0.0) for c in cands[:k]]


class FakeReranker:
    """Deterministic, no model: score = number of query tokens found in text."""

    def __init__(self) -> None:
        self.calls = 0

    def rerank(self, query: str, cands: list[Chunk], k: int) -> list[tuple[Chunk, float]]:
        self.calls += 1
        terms = set(query.lower().split())
        scored = [(c, float(sum(1 for t in terms if t in c.text.lower()))) for c in cands]
        # stable: keep input order among ties
        scored.sort(key=lambda cs: -cs[1])
        return scored[:k]


class CrossEncoderReranker:
    """Pretrained cross-encoder (sentence-transformers), batch scoring.

    The model is loaded lazily on first rerank() call so tests and offline
    environments never trigger a download at construction time.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _load(self) -> None:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)

    def rerank(self, query: str, cands: list[Chunk], k: int) -> list[tuple[Chunk, float]]:
        if not cands or k <= 0:
            return []
        self._load()
        pairs = [[query, c.text] for c in cands]
        scores = self._model.predict(pairs, batch_size=32)
        ranked = sorted(zip(cands, scores, strict=True), key=lambda cs: -float(cs[1]))
        return [(c, float(s)) for c, s in ranked[:k]]
