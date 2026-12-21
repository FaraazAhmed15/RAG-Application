"""Embedders: SentenceTransformer (lazy import) and a deterministic FakeEmbedder."""

import hashlib

import numpy as np
from numpy.typing import NDArray

from tracerag.config import get_settings

FloatArray = NDArray[np.float32]


def l2_normalize(vecs: NDArray[np.float32]) -> FloatArray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.asarray(vecs / norms, dtype=np.float32)


class SentenceTransformerEmbedder:
    """Pretrained sentence-transformers model, batched, GPU if available."""

    def __init__(self, model_name: str | None = None, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        cfg = get_settings()
        self.model_name = model_name or cfg.embedding_model
        self.batch_size = batch_size
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
        self.model = SentenceTransformer(self.model_name, device=device)

    def embed(self, texts: list[str]) -> FloatArray:
        out: list[FloatArray] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            vecs = self.model.encode(
                batch,
                batch_size=self.batch_size,
                normalize_embeddings=False,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            out.append(np.asarray(vecs, dtype=np.float32))
        if not out:
            return np.zeros((0, 1), dtype=np.float32)
        return l2_normalize(np.vstack(out))


class FakeEmbedder:
    """Hash-seeded unit vectors. Deterministic, no model download; for tests only."""

    def __init__(self, dim: int = 32):
        self.dim = dim
        self.embedded = 0

    def embed(self, texts: list[str]) -> FloatArray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
            rng = np.random.default_rng(seed)
            vecs[i] = rng.standard_normal(self.dim).astype(np.float32)
        self.embedded += len(texts)
        return l2_normalize(vecs)
