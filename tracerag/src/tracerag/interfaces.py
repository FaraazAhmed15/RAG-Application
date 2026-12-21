"""Protocols for swappable components. Do not change signatures silently."""

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from tracerag.types import Chunk, Document, LLMResult

FloatArray = NDArray[np.float32]


@runtime_checkable
class Chunker(Protocol):
    def chunk(self, doc: Document) -> list[Chunk]: ...


@runtime_checkable
class Embedder(Protocol):
    def embed(self, texts: list[str]) -> FloatArray:
        """(n, d) float32, L2-normalized."""
        ...


@runtime_checkable
class VectorIndex(Protocol):
    def add(self, ids: list[int], vecs: FloatArray) -> None: ...
    def search(self, q: FloatArray, k: int) -> list[tuple[int, float]]:
        """(id, score) descending."""
        ...

    def save(self, path: str) -> None: ...

    @classmethod
    def load(cls, path: str) -> "VectorIndex": ...


@runtime_checkable
class KeywordIndex(Protocol):
    def add(self, ids: list[int], texts: list[str]) -> None: ...
    def search(self, query: str, k: int) -> list[tuple[int, float]]: ...


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, cands: list[Chunk], k: int) -> list[tuple[Chunk, float]]: ...


@runtime_checkable
class LLM(Protocol):
    def generate(self, prompt: str, **kw: object) -> LLMResult: ...
