import pytest

from tracerag.index.bm25 import BM25Index

# Toy corpus (stopword "the" removed by tokenizer)
CORPUS = [
    (1, "the quick brown fox"),  # dl=3
    (2, "the lazy dog"),  # dl=2
    (3, "fox fox fox jumps"),  # dl=4
    (4, "dog fox"),  # dl=2
]
# Hand-computed with k1=1.2, b=0.75, idf=ln(1+(N-n+0.5)/(n+0.5)), N=4, avgdl=2.75
IDF_FOX = 0.3566749439
IDF_DOG = 0.6931471806
IDF_QUICK = 1.2039728043
AVGDL = 2.75


def _score(tf: int, dl: int, idf: float) -> float:
    k1, b = 1.2, 0.75
    return idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / AVGDL))


def _built() -> BM25Index:
    idx = BM25Index()
    idx.add([i for i, _t in CORPUS], [t for _i, t in CORPUS])
    return idx


class TestHandComputed:
    def test_scores_for_fox(self) -> None:
        res = dict(_built().search("fox", 4))
        assert res[3] == pytest.approx(_score(3, 4, IDF_FOX), abs=1e-4)
        assert res[4] == pytest.approx(_score(1, 2, IDF_FOX), abs=1e-4)
        assert res[1] == pytest.approx(_score(1, 3, IDF_FOX), abs=1e-4)

    def test_scores_multi_term(self) -> None:
        res = dict(_built().search("fox dog", 4))
        assert res[4] == pytest.approx(_score(1, 2, IDF_FOX) + _score(1, 2, IDF_DOG), abs=1e-4)

    def test_ordering(self) -> None:
        ids = [i for i, _s in _built().search("fox", 4)]
        assert ids[:3] == [3, 4, 1]  # tf=3 wins; shorter doc beats longer at same tf


class TestBehavior:
    def test_incremental_equals_bulk(self) -> None:
        bulk = _built()
        inc = BM25Index()
        for i, t in CORPUS:
            inc.add([i], [t])
        assert bulk.search("fox dog quick", 4) == inc.search("fox dog quick", 4)

    def test_unknown_terms_ignored(self) -> None:
        res = _built().search("zebra unicorn", 4)
        assert res == []

    def test_mixed_known_unknown(self) -> None:
        res = _built().search("zebra fox", 1)
        assert res[0][0] == 3

    def test_empty_query(self) -> None:
        assert _built().search("", 4) == []

    def test_stopwords_removed(self) -> None:
        idx = _built()
        assert idx.search("the", 4) == []

    def test_length_normalization_prefers_short_doc(self) -> None:
        idx = BM25Index()
        idx.add([1, 2], ["dog", "dog " + " ".join(["filler"] * 9) + " dog"])
        res = dict(idx.search("dog", 2))
        assert res[1] > res[2]  # same tf, shorter doc scores higher


class TestPersistence:
    def test_save_load_round_trip(self, tmp_path) -> None:
        idx = _built()
        path = str(tmp_path / "bm25")
        idx.save(path)
        loaded = BM25Index.load(path)
        assert loaded.search("fox dog", 4) == idx.search("fox dog", 4)
        assert loaded._N == idx._N and loaded.avgdl == pytest.approx(idx.avgdl)
