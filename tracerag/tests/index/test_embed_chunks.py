from tracerag.index.brute import BruteForceIndex
from tracerag.index.embedder import FakeEmbedder
from tracerag.ingest.embed_chunks import embed_all_chunks
from tracerag.ingest.store import Store
from tracerag.types import Chunk, Document


def _store_with_chunks(n: int) -> Store:
    store = Store(":memory:")
    store.add_document(Document(id="doc-1", source="s", text="t", meta={}), "dh")
    chunks = [
        Chunk(
            id=f"doc-1-{i:04d}",
            doc_id="doc-1",
            text=f"chunk text number {i}",
            start=0,
            end=10,
            section="",
            meta={"content_hash": f"{i + 1:015x}"},
        )
        for i in range(n)
    ]
    store.add_chunks(chunks)
    return store


class TestEmbedAllChunks:
    def test_embeds_all_then_skips_existing(self) -> None:
        store = _store_with_chunks(5)
        embedder = FakeEmbedder(dim=8)
        index = BruteForceIndex()
        added1 = embed_all_chunks(store, embedder, index, batch_size=2)
        assert added1 == 5 and embedder.embedded == 5 and len(index.known_ids) == 5
        added2 = embed_all_chunks(store, embedder, index, batch_size=2)
        assert added2 == 0 and embedder.embedded == 5  # only new chunks embedded

    def test_searchable_after_embed(self) -> None:
        store = _store_with_chunks(3)
        index = BruteForceIndex()
        embed_all_chunks(store, FakeEmbedder(dim=8), index)
        res = index.search(FakeEmbedder(dim=8).embed(["chunk text number 0"])[0], 1)
        assert len(res) == 1
