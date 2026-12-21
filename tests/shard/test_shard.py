"""Sharding tests: ShardService, stats merge, split tool, doc partitioning."""

from __future__ import annotations

import numpy as np
import pytest

from tracerag.index.bm25 import BM25Index, GlobalStats
from tracerag.index.brute import BruteForceIndex
from tracerag.index.embedder import FakeEmbedder
from tracerag.index.persist import IndexBundle
from tracerag.ingest.store import Store
from tracerag.shard.shard import ShardService, chunk_vid, doc_shard
from tracerag.shard.split import split_index
from tracerag.types import Chunk, Document

DIM = 16


def make_corpus(n_docs: int = 12, chunks_per: int = 2) -> list[Chunk]:
    chunks: list[Chunk] = []
    for d in range(n_docs):
        for c in range(chunks_per):
            chunks.append(
                Chunk(
                    id=f"doc{d}::c{c}",
                    doc_id=f"doc{d}",
                    text=f"topic{d} filler{d}{c} retrieval augmented generation notes",
                    start=c * 40,
                    end=c * 40 + 40,
                    section="body",
                    meta={"content_hash": f"ch-{d}-{c}"},
                )
            )
    return chunks


def build_service(chunks: list[Chunk]) -> ShardService:
    emb = FakeEmbedder(DIM)
    vi, ki = BruteForceIndex(), BM25Index()
    vecs = emb.embed([c.text for c in chunks])
    vi.add([chunk_vid(c.id) for c in chunks], vecs)
    ki.add([chunk_vid(c.id) for c in chunks], [c.text for c in chunks])
    return ShardService(vi, ki)


def test_doc_shard_stable_and_bounded() -> None:
    assert doc_shard("doc1", 2) == doc_shard("doc1", 2)
    for d in range(50):
        assert 0 <= doc_shard(f"doc{d}", 3) < 3
    with pytest.raises(ValueError):
        doc_shard("doc1", 0)


def test_documents_never_straddle_shards() -> None:
    chunks = make_corpus(n_docs=30)
    by_doc: dict[str, set[int]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, set()).add(doc_shard(c.doc_id, 2))
    assert all(len(shards) == 1 for shards in by_doc.values())


def test_shard_search_matches_direct_indexes() -> None:
    chunks = make_corpus()
    svc = build_service(chunks)
    emb = FakeEmbedder(DIM)
    q = "topic3 retrieval"
    qv = emb.embed([q])[0]
    vec_hits, bm_hits = svc.search(qv, q, 5)
    assert vec_hits == svc._vi.search(qv, 5)
    assert bm_hits == svc._ki.search(q, 5)  # no global stats -> local scoring


def test_global_stats_rescale_bm25() -> None:
    # A term rare globally but common in one shard must score differently
    # under local vs global idf (df and N come from the whole collection).
    svc = build_service(make_corpus())
    gs = GlobalStats(n=10_000, avgdl=8.0, df={"topic3": 5})
    _, bm_local = svc.search(np.zeros(DIM, dtype=np.float32), "topic3", 5)
    _, bm_global = svc.search(np.zeros(DIM, dtype=np.float32), "topic3", 5, global_stats=gs)
    assert [i for i, _ in bm_local] == [i for i, _ in bm_global]
    # df=5 out of N=10000 is rarer than local df=2 of N=24 -> bigger global idf
    assert bm_global[0][1] > bm_local[0][1]


def test_collection_stats_reports_n_avgdl_df() -> None:
    svc = build_service(make_corpus(n_docs=4, chunks_per=2))
    stats = svc.stats(["topic1", "nosuchterm"])
    assert stats["n"] == 8
    assert stats["avgdl"] > 0
    assert stats["df"]["topic1"] == 2  # both chunks of doc 1 contain topic1
    assert stats["df"]["nosuchterm"] == 0


def _fill_store(path: str, chunks: list[Chunk]) -> None:
    store = Store(path)
    for d in sorted({c.doc_id for c in chunks}):
        doc = Document(id=d, source=f"{d}.md", text="unused")
        store.add_document(doc, f"hash-{d}")
    store.add_chunks(chunks)
    store.close()


def test_split_index_creates_consistent_shards(tmp_path) -> None:
    chunks = make_corpus(n_docs=10, chunks_per=2)
    db = str(tmp_path / "db.sqlite")
    _fill_store(db, chunks)
    emb = FakeEmbedder(DIM)
    vi, ki = BruteForceIndex(), BM25Index()
    vecs = emb.embed([c.text for c in chunks])
    vids = [chunk_vid(c.id) for c in chunks]
    vi.add(vids, vecs)
    ki.add(vids, [c.text for c in chunks])
    IndexBundle.save(str(tmp_path / "index"), vi, ki, "fake-model")

    bases = split_index(db, str(tmp_path / "index"), 2, str(tmp_path / "shards"))

    assert len(bases) == 2
    total = 0
    for i, base in enumerate(bases):
        svi, ski, _m = IndexBundle.load(base, BruteForceIndex, "fake-model")
        shard_vids = set(ski._doc_len)
        total += len(shard_vids)
        # every chunk on this shard belongs to a doc routed here
        for c in chunks:
            if doc_shard(c.doc_id, 2) == i:
                assert chunk_vid(c.id) in shard_vids
            else:
                assert chunk_vid(c.id) not in shard_vids
    assert total == len(chunks)
