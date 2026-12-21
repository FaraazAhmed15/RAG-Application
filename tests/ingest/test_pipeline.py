from pathlib import Path

from tracerag.ingest.pipeline import ingest_path
from tracerag.ingest.store import Store

MD = """# Doc

Alpha sentence one. Alpha sentence two. Alpha sentence three.

## Sub

Beta text here. More beta text follows.
"""


def _make(tmp_path: Path, name: str = "f.md", body: str = MD) -> Path:
    p = tmp_path / name
    p.write_text(body)
    return p


class TestPipeline:
    def test_first_ingest(self, tmp_path) -> None:
        rep = ingest_path(_make(tmp_path), store=Store(":memory:"))
        assert rep.files_ok == 1 and rep.files_failed == 0
        assert rep.chunks_added > 0 and rep.duplicates_skipped == 0

    def test_unchanged_file_skipped(self, tmp_path) -> None:
        p = _make(tmp_path)
        store = Store(":memory:")
        first = ingest_path(p, store=store)
        second = ingest_path(p, store=store)
        assert second.files_ok == 1
        assert second.chunks_added == 0
        assert second.duplicates_skipped == 0
        assert first.chunks_added == store.count()

    def test_edited_file_replaced(self, tmp_path) -> None:
        p = _make(tmp_path)
        store = Store(":memory:")
        ingest_path(p, store=store)
        old_ids = [c.id for c in store.iter_chunks()]
        assert old_ids
        edited = MD.replace("Beta text here.", "Gamma replaced content here now.")
        p.write_text(edited)
        rep = ingest_path(p, store=store)
        assert rep.chunks_added > 0
        texts = [c.text for c in store.iter_chunks()]
        assert not any("Beta text here" in t for t in texts)
        assert any("Gamma replaced" in t for t in texts)

    def test_failed_file_does_not_stop_batch(self, tmp_path) -> None:
        (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
        _make(tmp_path, "good.md")
        rep = ingest_path(tmp_path, store=Store(":memory:"))
        assert rep.files_failed == 1 and rep.files_ok == 1
        assert rep.errors and "bad.pdf" in str(rep.errors[0])

    def test_dir_and_single_file(self, tmp_path) -> None:
        _make(tmp_path, "a.md")
        _make(tmp_path, "b.md", body=MD.replace("Alpha", "Delta"))
        rep = ingest_path(tmp_path, store=Store(":memory:"))
        assert rep.files_ok == 2
