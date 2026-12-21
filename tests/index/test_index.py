import numpy as np

from tracerag.index.brute import BruteForceIndex
from tracerag.index.embedder import FakeEmbedder
from tracerag.index.topk import TopK


class TestTopK:
    def test_matches_sorted(self) -> None:
        rng = np.random.default_rng(42)
        scores = rng.uniform(-1, 1, size=1000)
        ids = list(range(1000))
        pairs = list(zip(scores, ids, strict=True))
        expected = [i for _s, i in sorted(pairs, key=lambda p: (-p[0], p[1]))][:10]
        tk = TopK(10)
        for s, i in pairs:
            tk.push(float(s), int(i))
        assert [i for i, _s in tk.results()] == expected
        assert len(tk.results()) == 10

    def test_stable_tie_break_by_id(self) -> None:
        tk = TopK(2)
        tk.push(0.5, 9)
        tk.push(0.5, 3)
        tk.push(0.9, 1)
        assert tk.results() == [(1, 0.9), (3, 0.5)]  # smaller id wins the tie

    def test_k_zero_and_overflow(self) -> None:
        assert TopK(0).results() == []
        tk = TopK(3)
        for i in range(10):
            tk.push(float(i), i)
        assert tk.results() == [(9, 9.0), (8, 8.0), (7, 7.0)]


class TestBruteForce:
    def test_known_answer(self) -> None:
        idx = BruteForceIndex()
        idx.add([1, 2], np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
        res = idx.search(np.array([1.0, 0.0], dtype=np.float32), 2)
        assert res[0][0] == 1 and res[0][1] > 0.99
        assert res[1][0] == 2 and abs(res[1][1]) < 1e-6

    def test_normalized_query(self) -> None:
        idx = BruteForceIndex()
        idx.add([1], np.array([[1.0, 0.0]], dtype=np.float32))
        res = idx.search(np.array([5.0, 0.0], dtype=np.float32), 1)
        assert abs(res[0][1] - 1.0) < 1e-6  # scale-invariant after normalization

    def test_save_load_round_trip(self, tmp_path) -> None:
        idx = BruteForceIndex()
        vecs = np.array([[1.0, 0.0], [0.7, 0.7], [0.0, 1.0]], dtype=np.float32)
        ids = [10, 20, 30]
        idx.add(ids, vecs)
        p = str(tmp_path / "index")
        idx.save(p)
        loaded = BruteForceIndex.load(p)
        q = np.array([1.0, 0.0], dtype=np.float32)
        assert loaded.search(q, 3) == idx.search(q, 3)

    def test_empty_and_small_k(self) -> None:
        idx = BruteForceIndex()
        assert idx.search(np.array([1.0, 0.0]), 3) == []
        idx.add([1], np.array([[1.0, 0.0]]))
        assert len(idx.search(np.array([1.0, 0.0]), 100)) == 1


class TestEmbedders:
    def test_fake_embedder_shape_norm_deterministic(self) -> None:
        e = FakeEmbedder(dim=16)
        v1 = e.embed(["hello world", "second text"])
        assert v1.shape == (2, 16) and v1.dtype == np.float32
        norms = np.linalg.norm(v1, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)
        v2 = e.embed(["hello world", "second text"])
        assert np.array_equal(v1, v2)

    def test_fake_embedder_distinct_texts(self) -> None:
        e = FakeEmbedder(dim=16)
        v = e.embed(["alpha", "beta"])
        assert not np.array_equal(v[0], v[1])

    def test_satisfies_protocol(self) -> None:
        from tracerag.interfaces import Embedder

        assert isinstance(FakeEmbedder(), Embedder)
