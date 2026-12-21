"""Brute-force cosine index: matrix multiply + argpartition. Ground truth for tests."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from tracerag.index.embedder import l2_normalize
from tracerag.index.topk import TopK

FloatArray = NDArray[np.float32]


class BruteForceIndex:
    def __init__(self) -> None:
        self._vecs: FloatArray = np.zeros((0, 1), dtype=np.float32)
        self._ids: NDArray[np.int64] = np.zeros(0, dtype=np.int64)
        self._dim: int | None = None

    @property
    def known_ids(self) -> set[int]:
        return set(int(i) for i in self._ids)

    def add(self, ids: Sequence[int], vecs: NDArray[np.float32]) -> None:
        v = np.asarray(vecs, dtype=np.float32)
        if v.ndim == 1:
            v = v.reshape(1, -1)
        if self._dim is None:
            self._dim = int(v.shape[1])
            self._vecs = np.zeros((0, self._dim), dtype=np.float32)
        if v.shape[1] != self._dim:
            raise ValueError(f"dim mismatch: {v.shape[1]} != {self._dim}")
        if v.shape[0] == 0:
            return
        self._vecs = np.vstack([self._vecs, l2_normalize(v)])
        self._ids = np.concatenate([self._ids, np.asarray(list(ids), dtype=np.int64)])

    def search(self, q: NDArray[np.float32], k: int) -> list[tuple[int, float]]:
        if k <= 0 or self._vecs.shape[0] == 0:
            return []
        qv = l2_normalize(np.asarray(q, dtype=np.float32).reshape(1, -1))[0]
        scores = self._vecs @ qv
        n = int(scores.shape[0])
        cand = np.argpartition(scores, n - k)[n - k :] if n > k else np.arange(n)
        tk = TopK(k)
        for i in cand:
            tk.push(float(scores[i]), int(self._ids[i]))
        return tk.results()

    def save(self, path: str) -> None:
        np.save(f"{path}.vecs.npy", self._vecs)
        np.save(f"{path}.ids.npy", self._ids)

    @classmethod
    def load(cls, path: str) -> "BruteForceIndex":
        idx = cls()
        idx._vecs = np.load(f"{path}.vecs.npy").astype(np.float32)
        idx._ids = np.load(f"{path}.ids.npy").astype(np.int64)
        idx._dim = int(idx._vecs.shape[1]) if idx._vecs.size else None
        return idx
