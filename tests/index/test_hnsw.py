import numpy as np
import pytest

from tracerag.index.brute import BruteForceIndex
from tracerag.index.hnsw import HNSWIndex

DIM = 64


def _unit_vecs(n: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, DIM)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _recall(hnsw: HNSWIndex, brute: BruteForceIndex, vecs: np.ndarray, k: int = 10) -> float:
    hits = total = 0
    for q in vecs:
        got = {i for i, _s in hnsw.search(q, k)}
        want = {i for i, _s in brute.search(q, k)}
        hits += len(got & want)
        total += k
    return hits / total


@pytest.fixture(scope="module")
def built() -> tuple[HNSWIndex, BruteForceIndex, np.ndarray]:
    vecs = _unit_vecs(5000)
    ids = list(range(5000))
    hnsw = HNSWIndex(m=16, ef_construction=100, ef_search=50, seed=42)
    hnsw.add(ids, vecs)
    brute = BruteForceIndex()
    brute.add(ids, vecs)
    return hnsw, brute, vecs


class TestInvariants:
    def test_graph_invariants(self) -> None:
        vecs = _unit_vecs(200, seed=1)
        idx = HNSWIndex(m=8, ef_construction=32, seed=0)
        idx.add(list(range(200)), vecs)
        for node, links in enumerate(idx.levels_links()):
            for level, nbrs in links.items():
                cap = 2 * idx.m if level == 0 else idx.m
                assert node not in nbrs, "self-loop"
                assert len(nbrs) == len(set(nbrs)), "duplicate neighbor"
                assert len(nbrs) <= cap, f"degree {len(nbrs)} > {cap} at L{level}"
        assert idx._levels[idx._entry] == idx._max_level

    def test_entry_point_at_max_level(self) -> None:
        idx = HNSWIndex(m=4, ef_construction=16, seed=3)
        idx.add([0], _unit_vecs(1, seed=5))
        assert idx._entry == 0 and idx._max_level == idx._levels[0]


class TestCorrectness:
    def test_recall_5000(self, built: tuple[HNSWIndex, BruteForceIndex, np.ndarray]) -> None:
        hnsw, brute, vecs = built
        r = _recall(hnsw, brute, vecs[:500], k=10)
        assert r >= 0.95, f"recall@10={r:.3f} < 0.95"

    def test_recall_monotonic_in_ef(self) -> None:
        vecs = _unit_vecs(1000, seed=11)
        idx = HNSWIndex(m=16, ef_construction=100, ef_search=10, seed=42)
        idx.add(list(range(1000)), vecs)
        brute = BruteForceIndex()
        brute.add(list(range(1000)), vecs)
        recalls = []
        for ef in (10, 50, 100):
            idx._efs = ef
            recalls.append(_recall(idx, brute, vecs[:200], k=10))
        assert all(a <= b + 1e-9 for a, b in zip(recalls, recalls[1:], strict=False))


class TestEdgeCases:
    def test_empty_index(self) -> None:
        idx = HNSWIndex()
        q = np.zeros(DIM, dtype=np.float32)
        assert idx.search(q, 5) == []

    def test_k_greater_than_n(self) -> None:
        idx = HNSWIndex(seed=0)
        idx.add([1], _unit_vecs(1, seed=2))
        res = idx.search(_unit_vecs(1, seed=3)[0], 10)
        assert len(res) == 1 and res[0][0] == 1

    def test_single_element_search(self) -> None:
        idx = HNSWIndex(seed=0)
        v = _unit_vecs(1, seed=9)
        idx.add([42], v)
        assert idx.search(v[0], 1)[0][0] == 42

    def test_duplicate_vectors_both_returned(self) -> None:
        idx = HNSWIndex(seed=0)
        v = _unit_vecs(1, seed=13)
        idx.add([1, 2], np.vstack([v, v]))
        res = idx.search(v[0], 2)
        assert {i for i, _s in res} == {1, 2}


class TestDeterminismAndPersistence:
    def test_same_seed_same_results(self) -> None:
        vecs = _unit_vecs(300, seed=21)
        a = HNSWIndex(m=8, ef_construction=32, ef_search=32, seed=99)
        b = HNSWIndex(m=8, ef_construction=32, ef_search=32, seed=99)
        for idx in (a, b):
            idx.add(list(range(300)), vecs)
        q = vecs[0]
        assert a.search(q, 10) == b.search(q, 10)

    def test_save_load_identical_results(self, tmp_path, built) -> None:
        hnsw, _brute, vecs = built
        path = str(tmp_path / "hnsw")
        hnsw.save(path)
        loaded = HNSWIndex.load(path)
        for q in vecs[:50]:
            assert hnsw.search(q, 10) == loaded.search(q, 10)
