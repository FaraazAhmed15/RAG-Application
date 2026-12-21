from tracerag.ingest.store import Store
from tracerag.types import Chunk, Document


def _doc(doc_id: str = "doc-1") -> Document:
    return Document(id=doc_id, source="s.txt", text="hello world", meta={"k": "v"})


def _chunk(i: int, doc_id: str = "doc-1") -> Chunk:
    text = f"chunk text {i}"
    return Chunk(
        id=f"{doc_id}-{i:04d}",
        doc_id=doc_id,
        text=text,
        start=0,
        end=len(text),
        section="s",
        meta={"content_hash": f"hash{i}-{doc_id}"},
    )


class TestStore:
    def test_schema_version(self) -> None:
        store = Store(":memory:")
        assert store.schema_version() == 1

    def test_document_round_trip(self) -> None:
        store = Store(":memory:")
        store.add_document(_doc(), "hash-abc")
        assert store.get_document_hash("doc-1") == "hash-abc"
        assert store.get_document_hash("doc-x") is None

    def test_chunk_round_trip(self) -> None:
        store = Store(":memory:")
        store.add_document(_doc(), "h")
        store.add_chunks([_chunk(1), _chunk(2)])
        assert store.count() == 2
        c = store.get_chunk("doc-1-0001")
        assert (
            c is not None and c.text == "chunk text 1" and c.meta == {"content_hash": "hash1-doc-1"}
        )
        got = store.get_chunks(["doc-1-0001", "doc-1-0002", "missing"])
        assert [x.id for x in got] == ["doc-1-0001", "doc-1-0002"]
        assert [x.id for x in store.iter_chunks()] == ["doc-1-0001", "doc-1-0002"]

    def test_add_chunks_skips_duplicate_hash(self) -> None:
        store = Store(":memory:")
        store.add_document(_doc(), "h")
        assert store.add_chunks([_chunk(1)]) == 1
        assert store.add_chunks([_chunk(1), _chunk(2)]) == 1
        assert store.count() == 2

    def test_delete_document_chunks(self) -> None:
        store = Store(":memory:")
        store.add_document(_doc(), "h")
        store.add_chunks([_chunk(1), _chunk(2)])
        store.delete_document_chunks("doc-1")
        assert store.count() == 0

    def test_persistence(self, tmp_path) -> None:
        p = str(tmp_path / "t.db")
        store = Store(p)
        store.add_document(_doc(), "h")
        store.add_chunks([_chunk(1)])
        store.close()
        store2 = Store(p)
        assert store2.count() == 1
        assert store2.get_chunk("doc-1-0001") is not None
