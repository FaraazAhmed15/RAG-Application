from tracerag.ingest.chunker import StructureAwareChunker
from tracerag.ingest.parsers import parse
from tracerag.types import Document

MD = """# Alpha

Intro sentence one. Intro sentence two. More words to fill up space here now.

## Sub

Body content here. Another sentence follows. Yet more filler text to force splits.

```python
x = 1
y = 2
```

# Beta

Final text. Done.
"""


def _chunk_doc(text: str, source: str = "t.md", **kw):
    doc = Document(id="doc-1", source=source, text=text, meta={})
    return StructureAwareChunker(**kw).chunk(doc), doc


def test_determinism() -> None:
    a, _ = _chunk_doc(MD, chunk_size=12, chunk_overlap=4)
    b, _ = _chunk_doc(MD, chunk_size=12, chunk_overlap=4)
    assert [(c.id, c.meta["content_hash"], c.text) for c in a] == [
        (c.id, c.meta["content_hash"], c.text) for c in b
    ]
    assert len({c.meta["content_hash"] for c in a}) == len(a)


def test_offsets_map_back() -> None:
    chunks, doc = _chunk_doc(MD, chunk_size=12, chunk_overlap=4)
    assert chunks
    for c in chunks:
        core = doc.text[c.start : c.end]
        assert core
        assert c.text.endswith(core)


def test_no_mid_sentence_split() -> None:
    chunks, doc = _chunk_doc(MD, chunk_size=12, chunk_overlap=4)
    for c in chunks:
        core = doc.text[c.start : c.end]
        assert core.rstrip().endswith((".", "?", "!", '"', "`")) or c.end == len(doc.text)


def test_overlap_between_chunks() -> None:
    chunks, doc = _chunk_doc(MD, chunk_size=12, chunk_overlap=4)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        if (
            prev.section != nxt.section
            or nxt.start > prev.end + 2
            or "```" in prev.text
            or "```" in nxt.text
        ):
            continue  # overlap only required between adjacent prose chunks
        wp, wn = prev.text.split(), nxt.text.split()
        k = min(len(wp), len(wn))
        while k > 0 and wn[:k] != wp[-k:]:
            k -= 1
        assert k >= 1


def test_code_block_kept_whole() -> None:
    chunks, _ = _chunk_doc(MD, chunk_size=12, chunk_overlap=4)
    whole = [c for c in chunks if "x = 1" in c.text]
    assert len(whole) == 1 and "y = 2" in whole[0].text


def test_chunk_size_respected() -> None:
    chunks, doc = _chunk_doc(MD, chunk_size=12, chunk_overlap=4)
    for c in chunks:
        assert len(doc.text[c.start : c.end].split()) <= 12


def test_chunk_metadata_and_sections() -> None:
    doc = parse_md()
    chunks = StructureAwareChunker(chunk_size=12, chunk_overlap=4).chunk(doc)
    for c in chunks:
        assert c.doc_id == doc.id
        assert c.meta["source"] == doc.source
        assert len(c.meta["content_hash"]) == 16
    assert {c.section for c in chunks} >= {"Alpha", "Sub", "Beta"}


def parse_md():
    import tempfile
    from pathlib import Path

    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
        f.write(MD)
        name = f.name
    return parse(Path(name))
