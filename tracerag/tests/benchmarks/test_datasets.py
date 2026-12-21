"""Tests for benchmark dataset helpers (Phase 6A).

Pure numpy + stdlib, small data, no network, no faiss import.
"""

from __future__ import annotations

import numpy as np
import pytest
from benchmarks.datasets import (
    exact_ground_truth,
    load_fvecs,
    load_npy,
    make_clustered,
    percentile,
    split_queries,
)

# -- make_clustered -------------------------------------------------------


def test_make_clustered_deterministic_and_normalized() -> None:
    a = make_clustered(n=500, dim=32, n_clusters=4, cluster_std=0.3, seed=7)
    b = make_clustered(n=500, dim=32, n_clusters=4, cluster_std=0.3, seed=7)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (500, 32)
    assert a.dtype == np.float32
    norms = np.linalg.norm(a, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_make_clustered_differs_across_seeds() -> None:
    a = make_clustered(n=100, dim=16, n_clusters=3, cluster_std=0.2, seed=1)
    b = make_clustered(n=100, dim=16, n_clusters=3, cluster_std=0.2, seed=2)
    assert not np.allclose(a, b)


# -- split_queries ---------------------------------------------------------


def test_split_queries_disjoint_from_index() -> None:
    vecs = make_clustered(n=600, dim=16, n_clusters=3, cluster_std=0.2, seed=3)
    index, queries = split_queries(vecs, n_queries=50, seed=3)
    assert queries.shape == (50, 16)
    assert index.shape == (550, 16)
    # no query row equals any index row exactly
    match = (index[:, None, :] == queries[None, :, :]).all(axis=2).any(axis=0)
    assert not match.any()


def test_split_queries_deterministic() -> None:
    vecs = make_clustered(n=200, dim=8, n_clusters=2, cluster_std=0.1, seed=5)
    i1, q1 = split_queries(vecs, 20, seed=9)
    i2, q2 = split_queries(vecs, 20, seed=9)
    np.testing.assert_array_equal(i1, i2)
    np.testing.assert_array_equal(q1, q2)


# -- ground truth ----------------------------------------------------------


def test_exact_ground_truth_matches_naive(tmp_path: object) -> None:
    rng = np.random.default_rng(11)
    vecs = rng.normal(size=(500, 24)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    queries = rng.normal(size=(20, 24)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    gt = exact_ground_truth(vecs, queries, k=10, cache_dir=str(tmp_path))
    assert gt.shape == (20, 10)

    # naive reference: full scores per query
    for qi in range(20):
        sims = vecs @ queries[qi]
        top = np.argsort(-sims)[:10]
        np.testing.assert_array_equal(gt[qi], top)

    # cache hit: second call is byte-identical and fast (same content)
    gt2 = exact_ground_truth(vecs, queries, k=10, cache_dir=str(tmp_path))
    np.testing.assert_array_equal(gt, gt2)


def test_exact_ground_truth_cache_key_depends_on_data_and_k(tmp_path: object) -> None:
    rng = np.random.default_rng(2)
    vecs = rng.normal(size=(100, 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q = rng.normal(size=(4, 8)).astype(np.float32)
    gt_k5 = exact_ground_truth(vecs, q, k=5, cache_dir=str(tmp_path))
    gt_k3 = exact_ground_truth(vecs, q, k=3, cache_dir=str(tmp_path))
    assert gt_k5.shape[1] == 5
    assert gt_k3.shape[1] == 3
    # same ordering prefix
    np.testing.assert_array_equal(gt_k5[:, :3], gt_k3)


# -- percentile ------------------------------------------------------------


def test_percentile_basic() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == pytest.approx(2.5)
    assert percentile([1.0, 2.0, 3.0, 4.0], 100) == pytest.approx(4.0)
    assert percentile([5.0], 50) == pytest.approx(5.0)


def test_percentile_interpolation() -> None:
    # linear interpolation like numpy.percentile
    assert percentile([10.0, 20.0, 30.0], 50) == pytest.approx(20.0)
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 90) == pytest.approx(
        float(np.percentile([1, 2, 3, 4, 5], 90))
    )


# -- file loaders ----------------------------------------------------------


def test_load_npy_roundtrip(tmp_path: object) -> None:
    p = f"{tmp_path}/v.npy"
    vecs = make_clustered(10, 8, 2, 0.1, seed=1)
    np.save(p, vecs)
    loaded = load_npy(p)
    np.testing.assert_array_equal(loaded, vecs)
    assert loaded.dtype == np.float32


def test_load_fvecs_roundtrip(tmp_path: object) -> None:
    p = f"{tmp_path}/sift.fvecs"
    vecs = make_clustered(6, 4, 2, 0.1, seed=1)
    # write an fvecs file: dim | 0 | 0 | float32 values per record
    with open(p, "wb") as f:
        for row in vecs:
            f.write(np.int32(row.shape[0]).tobytes())
            f.write(np.zeros(2, dtype=np.int32).tobytes())
            f.write(row.astype(np.float32).tobytes())
    loaded = load_fvecs(p)
    # loader L2-normalizes; float32 division wobbles the last bit, so allclose
    np.testing.assert_allclose(loaded, vecs, atol=1e-6)


def test_load_fvecs_bvecs_dim_mismatch(tmp_path: object) -> None:
    with open(f"{tmp_path}/bad.fvecs", "wb") as f:
        f.write(np.int32(4).tobytes())
        f.write(np.zeros(2, dtype=np.int32).tobytes())
        f.write(np.zeros(3, dtype=np.float32).tobytes())  # dim says 4, only 3 floats
    with pytest.raises(ValueError, match="dim mismatch"):
        load_fvecs(f"{tmp_path}/bad.fvecs")
