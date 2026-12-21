from __future__ import annotations

from tracerag.api.jobs import _vid
from tracerag.config import get_settings
from tracerag.index.bm25 import BM25Index
from tracerag.index.brute import BruteForceIndex
from tracerag.index.embedder import SentenceTransformerEmbedder
from tracerag.index.persist import IndexBundle
from tracerag.ingest.store import Store


def main() -> int:
    settings = get_settings()
    store = Store(settings.db_path)
    chunks = list(store.iter_chunks())
    if not chunks:
        print("no chunks in DB; ingest documents first")
        return 1
    ids = [_vid(c.id) for c in chunks]
    texts = [c.text for c in chunks]

    vecs = SentenceTransformerEmbedder().embed(texts)
    vi = BruteForceIndex()
    vi.add(ids, vecs)
    ki = BM25Index()
    ki.add(ids, texts)
    version = IndexBundle.save(
        settings.index_dir, vector_index=vi, keyword_index=ki,
        embedding_model=settings.embedding_model,
    )
    print(f"rebuilt {settings.index_dir}: chunks={len(chunks)} dim={vecs.shape[1]} version={version}")
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
