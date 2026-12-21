import pytest

from tracerag.index.bm25 import BM25Index
from tracerag.index.brute import BruteForceIndex
from tracerag.index.embedder import FakeEmbedder
from tracerag.retrieval.hybrid import HybridRetriever, rrf_fuse

R1 = [(1, 0.9), (2, 0.8), (3, 0.7)]
R2 = [(3, 0.9), (1, 0.6)]


class TestRRF:
    def test_hand_computed(self) -> None:
        res = rrf_fuse([R1, R2], rrf_k=60, top_n=3)
        # d1: 1/61+1/62, d3: 1/61+1/63, d2: 1/62
        assert [i for i, _s in res] == [1, 3, 2]
        assert dict(res)[1] == pytest.approx(1 / 61 + 1 / 62, abs=1e-9)
        assert dict(res)[3] == pytest.approx(1 / 61 + 1 / 63, abs=1e-9)
        assert dict(res)[2] == pytest.approx(1 / 62, abs=1e-9)

    def test_top_n_truncates(self) -> None:
        res = rrf_fuse([R1, R2], rrf_k=60, top_n=2)
        assert [i for i, _s in res] == [1, 3]

    def test_weighted_variant(self) -> None:
        res = rrf_fuse([R1, R2], rrf_k=60, top_n=3, weights=[1.0, 0.0])
        assert [i for i, _s in res] == [1, 2, 3]  # second list zeroed out


def _retriever() -> HybridRetriever:
    texts = ["quick brown fox jumps", "lazy dog sleeps", "fox dog play"]
    bm = BM25Index()
    bm.add([0, 1, 2], texts)
    emb = FakeEmbedder(dim=8)
    vi = BruteForceIndex()
    vi.add([0, 1, 2], emb.embed(texts))
    return HybridRetriever(vector_index=vi, keyword_index=bm, embedder=emb)


class TestHybridRetriever:
    def test_vector_mode(self) -> None:
        res = _retriever().search("quick brown fox", k=2, mode="vector")
        assert len(res.ids) == 2 and res.vector_ranks
        assert not res.bm25_ranks

    def test_bm25_mode(self) -> None:
        res = _retriever().search("fox", k=2, mode="bm25")
        assert res.ids[0] in (0, 2) and res.bm25_ranks and not res.vector_ranks

    def test_hybrid_mode_merges_ranks(self) -> None:
        res = _retriever().search("fox dog", k=3, mode="hybrid")
        assert res.ids and res.scores
        assert res.vector_ranks and res.bm25_ranks
        assert len(res.ids) == len(set(res.ids))  # no duplicate ids

    def test_invalid_mode(self) -> None:
        with pytest.raises(ValueError, match="mode"):
            _retriever().search("fox", k=2, mode="bad")
