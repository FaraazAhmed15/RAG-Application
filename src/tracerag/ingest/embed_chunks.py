"""Fill the vector index from the store: embed only chunks not yet indexed."""

from tracerag.index.brute import BruteForceIndex
from tracerag.ingest.store import Store
from tracerag.types import Chunk

VectorIndexLike = BruteForceIndex  # same surface for HNSWIndex once it exists


def chunk_int_id(chunk: Chunk) -> int:
    """Stable int id for vector indexes: derived from the chunk content hash."""
    return int(str(chunk.meta["content_hash"])[:15], 16)


def embed_all_chunks(
    store: Store,
    embedder: object,
    index: VectorIndexLike,
    batch_size: int = 32,
) -> int:
    """Embed chunks missing from the index and add them. Returns number added."""
    pending = [c for c in store.iter_chunks() if chunk_int_id(c) not in index.known_ids]
    added = 0
    for i in range(0, len(pending), batch_size):
        batch = pending[i : i + batch_size]
        vecs = embedder.embed([c.text for c in batch])  # type: ignore[attr-defined]
        index.add([chunk_int_id(c) for c in batch], vecs)
        added += len(batch)
    return added
