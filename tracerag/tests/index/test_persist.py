import pytest

from tracerag.index.bm25 import BM25Index
from tracerag.index.hnsw import HNSWIndex
from tracerag.index.persist import IndexBundle


def _indexes() -> tuple[HNSWIndex, BM25Index]:
    texts = ["quick brown fox", "lazy dog", "fox dog"]
    bm = BM25Index()
    bm.add([0, 1, 2], texts)
    vecs = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.7, 0.7, 0.0],
    ]
    vi = HNSWIndex(m=4, ef_construction=16, ef_search=16, seed=1)
    vi.add([0, 1, 2], [[float(x) for x in v] for v in vecs])
    return vi, bm


class TestIndexBundle:
    def test_round_trip_identical_results(self, tmp_path) -> None:
        vi, bm = _indexes()
        base = str(tmp_path / "bundle")
        ver = IndexBundle.save(base, vi, bm, embedding_model="fake-model")
        vi2, bm2, manifest = IndexBundle.load(base, HNSWIndex, expected_model="fake-model")
        assert manifest["embedding_model"] == "fake-model"
        assert manifest["index_version"] == ver
        q = [1.0, 0.0, 0.0]
        assert vi2.search(q, 2) == vi.search(q, 2)
        assert bm2.search("fox", 3) == bm.search("fox", 3)

    def test_model_mismatch_raises(self, tmp_path) -> None:
        vi, bm = _indexes()
        base = str(tmp_path / "bundle")
        IndexBundle.save(base, vi, bm, embedding_model="fake-model")
        with pytest.raises(ValueError, match="embedding model"):
            IndexBundle.load(base, HNSWIndex, expected_model="other-model")

    def test_version_changes_with_chunk_count(self, tmp_path) -> None:
        vi, bm = _indexes()
        bm2 = BM25Index()
        bm2.add([0], ["quick brown fox"])
        base1, base2 = str(tmp_path / "b1"), str(tmp_path / "b2")
        v1 = IndexBundle.save(base1, vi, bm, embedding_model="m")
        v2 = IndexBundle.save(base2, vi, bm2, embedding_model="m")
        assert v1 != v2

    def test_version_stable_for_same_inputs(self, tmp_path) -> None:
        vi, bm = _indexes()
        v1 = IndexBundle.save(str(tmp_path / "b1"), vi, bm, embedding_model="m")
        v2 = IndexBundle.save(str(tmp_path / "b2"), vi, bm, embedding_model="m")
        assert v1 == v2
