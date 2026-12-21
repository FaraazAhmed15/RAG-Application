"""Bundle persistence: vector index + BM25 index + manifest with index_version."""

import hashlib
import json
from datetime import UTC, datetime
from typing import Any, Protocol, TypeVar

_VectorLike = TypeVar("_VectorLike")


class _KeywordIndexLike(Protocol):
    k1: float
    b: float

    def save(self, path: str) -> None: ...

    @classmethod
    def load(cls, path: str) -> Any: ...


class IndexBundle:
    """Saves/loads a vector index and a BM25 index with a manifest.

    index_version = hash of (embedding model, doc count, BM25 params):
    same inputs -> same version, any change -> cache invalidation.
    """

    @staticmethod
    def save(
        base_path: str,
        vector_index: Any,
        keyword_index: _KeywordIndexLike,
        embedding_model: str,
    ) -> str:
        n_docs = getattr(keyword_index, "_N", 0)
        version = hashlib.sha256(
            f"{embedding_model}|{n_docs}|{keyword_index.k1}|{keyword_index.b}".encode()
        ).hexdigest()[:16]
        vector_index.save(f"{base_path}.vector")
        keyword_index.save(f"{base_path}.bm25")
        manifest = {
            "index_version": version,
            "embedding_model": embedding_model,
            "vector_type": type(vector_index).__name__,
            "n_docs": n_docs,
            "bm25": {"k1": keyword_index.k1, "b": keyword_index.b},
            "created_at": datetime.now(UTC).isoformat(),
        }
        with open(f"{base_path}.manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)
        return version

    @staticmethod
    def load(
        base_path: str,
        vector_index_cls: type[Any],
        expected_model: str,
    ) -> tuple[Any, _KeywordIndexLike, dict[str, Any]]:
        with open(f"{base_path}.manifest.json") as f:
            manifest: dict[str, Any] = json.load(f)
        if manifest["embedding_model"] != expected_model:
            raise ValueError(
                f"embedding model mismatch: index was built with "
                f"{manifest['embedding_model']!r}, expected {expected_model!r}"
            )
        vector_index = vector_index_cls.load(f"{base_path}.vector")
        keyword_index = _load_bm25(f"{base_path}.bm25")
        return vector_index, keyword_index, manifest


def _load_bm25(path: str) -> Any:
    from tracerag.index.bm25 import BM25Index

    return BM25Index.load(path)
