"""Ingestion pipeline: parse -> chunk -> dedup -> store. Embedding is a later stage."""

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from tracerag.ingest.chunker import StructureAwareChunker
from tracerag.ingest.dedup import Deduplicator
from tracerag.ingest.parsers import ParseError, parse
from tracerag.ingest.store import Store
from tracerag.types import Chunk


@dataclass
class IngestReport:
    files_ok: int = 0
    files_failed: int = 0
    chunks_added: int = 0
    duplicates_skipped: int = 0
    errors: list[str] = field(default_factory=list)


_indexer: "_IndexerConfig | None" = None


class _IndexerConfig:
    """Optional embedder+index pair wired into the ingest hook (Phase 2A)."""

    def __init__(self, embedder: object, index: object):
        self.embedder = embedder
        self.index = index


def configure_indexer(embedder: object, index: object) -> None:
    global _indexer
    _indexer = _IndexerConfig(embedder, index)


def _embed_and_index(chunks: list[Chunk]) -> None:
    """Embedding/indexing hook. Active only after configure_indexer() is called."""
    if _indexer is None or not chunks:
        return
    from tracerag.index.brute import BruteForceIndex
    from tracerag.ingest.embed_chunks import chunk_int_id

    assert isinstance(_indexer.index, BruteForceIndex)
    index: BruteForceIndex = _indexer.index
    new = [c for c in chunks if chunk_int_id(c) not in index.known_ids]
    if new:
        vecs = _indexer.embedder.embed([c.text for c in new])  # type: ignore[attr-defined]
        index.add([chunk_int_id(c) for c in new], vecs)


def _doc_hash(doc_text: str) -> str:
    return hashlib.sha256(doc_text.encode()).hexdigest()


def _ingest_file(
    path: Path, store: Store, chunker: StructureAwareChunker, dedup: Deduplicator
) -> tuple[int, int]:
    """Returns (chunks_added, duplicates_skipped). Raises on parse failure."""
    doc = parse(path)
    doc.source = str(path)  # full path: unique per file, used for incremental re-ingest
    chunks = chunker.chunk(doc)
    doc_hash = _doc_hash(doc.text)
    existing = store.get_document_by_source(doc.source)
    if existing is not None and existing[1] == doc_hash:
        return 0, 0  # unchanged document: skip
    if existing is not None:
        store.delete_document(existing[0])  # changed document: replace chunks
    result = dedup.check(chunks)
    store.add_document(doc, doc_hash)
    added = store.add_chunks(result.new_chunks)
    _embed_and_index(result.new_chunks)
    return added, result.exact_duplicates + result.bloom_false_positives


def ingest_path(path_or_dir: str | Path, store: Store | None = None) -> IngestReport:
    """Ingest a file or every parseable file in a directory. Never crashes the batch."""
    root = Path(path_or_dir)
    files = sorted(root.iterdir()) if root.is_dir() else [root]
    store = store if store is not None else Store("data/tracerag.db")
    chunker = StructureAwareChunker()
    dedup = Deduplicator(store)
    report = IngestReport()
    for f in files:
        if not f.is_file():
            continue
        try:
            added, skipped = _ingest_file(f, store, chunker, dedup)
            report.files_ok += 1
            report.chunks_added += added
            report.duplicates_skipped += skipped
        except ParseError as exc:
            report.files_failed += 1
            report.errors.append(str(exc))
        except Exception as exc:  # defensive: one bad file must not stop the batch
            report.files_failed += 1
            report.errors.append(f"{f}: unexpected {type(exc).__name__}: {exc}")
    return report
