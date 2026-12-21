"""Benchmark datasets (Phase 6A).

All loaders return L2-normalized float32 arrays. No faiss, no network.

Why synthetic data must be CLUSTERED (not pure random):
Pure uniform random vectors in high dimensions are near-equidistant from each
other (concentration of measure), so every point is a "near neighbor" of every
query and ANN graph pruning barely changes the answer set — recall comes out
implausibly high and latency differences vanish. Real embedding spaces are far
from uniform: they form dense clusters with empty regions between them (a
Gaussian mixture approximates this). Clusters force the index to actually
navigate, so recall/latency numbers are meaningful. SIFT-style .fvecs/.bvecs
files are supported for people who want real distributions.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

FloatArray = np.ndarray


# -- loaders ----------------------------------------------------------------


def load_npy(path: str) -> FloatArray:
    """Load .npy embeddings; float32, L2-normalized (values assumed already normalized)."""
    vecs = np.load(path).astype(np.float32)
    if vecs.ndim != 2:
        raise ValueError(f"expected 2-D array in {path}, got shape {vecs.shape}")
    return vecs


def _record_size(path: str) -> int:
    size = Path(path).stat().st_size
    if size == 0 or size % 4 != 0:
        raise ValueError(f"{path}: file size {size} is not a multiple of 4 bytes")
    return size // 4  # int32 header + float32 data words per record


def load_fvecs(path: str) -> FloatArray:
    """Load SIFT-style .fvecs: each record = [dim(int32), 0(int32), 0(int32), dim floats]."""
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size < 4:
        raise ValueError(f"{path}: too short for one fvecs record")
    dim = int(raw[0])
    record = 3 + dim
    if raw.size % record != 0:
        raise ValueError(
            f"{path}: dim mismatch or truncated file (size not a multiple of one record)"
        )
    rows = raw.reshape(-1, record)
    if not np.all(rows[:, 0] == dim):
        raise ValueError(f"{path}: inconsistent dim field across records")
    vecs = rows[:, 3:].copy().view(np.float32)  # reinterpret int32 words as float32
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vecs / norms).astype(np.float32)


def load_bvecs(path: str) -> FloatArray:
    """Load SIFT-style .bvecs: each record = [dim(int32), 0(int32), 0(int32), dim uint8].

    Stored as raw record bytes; unlike fvecs the payload dtype differs from the
    header, so parse with a byte view.
    """
    size = Path(path).stat().st_size
    if size == 0:
        raise ValueError(f"{path}: empty file")
    raw = np.fromfile(path, dtype=np.uint8)
    dim = int(np.frombuffer(raw[:4].tobytes(), dtype=np.int32)[0])
    record = 12 + dim  # 3 int32 header + dim uint8 payload
    if size % record != 0:
        raise ValueError(f"{path}: size not a multiple of one record ({record} bytes)")
    n = size // record
    vecs = raw.reshape(n, record)[:, 12:].astype(np.float32)
    # byte-scale SIFT vectors live in positive orthant; normalize onto the sphere
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vecs / norms).astype(np.float32)


# -- synthetic clustered generator ------------------------------------------


def make_clustered(n: int, dim: int, n_clusters: int, cluster_std: float, seed: int) -> FloatArray:
    """L2-normalized float32 vectors from a Gaussian mixture (see module docstring)."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, dim))
    assign = rng.integers(0, n_clusters, size=n)
    vecs = centers[assign] + rng.normal(scale=cluster_std, size=(n, dim))
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vecs / norms).astype(np.float32)


def split_queries(vectors: FloatArray, n_queries: int, seed: int) -> tuple[FloatArray, FloatArray]:
    """Held-out queries: shuffle, take the last n_queries out; rest = index set.

    Queries drawn from the same mixture but NOT inserted into the index, so
    recall measures generalization, not memorization of stored points.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(vectors))
    if n_queries >= len(vectors):
        raise ValueError(f"n_queries {n_queries} >= dataset size {len(vectors)}")
    q_pos = order[:n_queries]
    idx_pos = order[n_queries:]
    return (
        np.ascontiguousarray(vectors[idx_pos], dtype=np.float32),
        np.ascontiguousarray(vectors[q_pos], dtype=np.float32),
    )


# -- exact ground truth ------------------------------------------------------


def _data_hash(parts: tuple[bytes, ...]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()[:16]


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolation percentile, matching numpy.percentile default."""
    if not values:
        raise ValueError("percentile of empty list")
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return float(xs[lo] * (1 - frac) + xs[hi] * frac)


def exact_ground_truth(
    vectors: FloatArray, queries: FloatArray, k: int, cache_dir: str | None
) -> np.ndarray:
    """Exact top-k indices per query (cosine, vectors pre-normalized).

    Batched matrix multiply in chunks — NEVER an n x n matrix (for n=1e6 that
    alone is 4 TB of float32). Results cached to .npy keyed by a SHA-256 of the
    vector bytes, query bytes and k, so repeated runs skip the recompute.
    """
    if k > len(vectors):
        raise ValueError(f"k={k} larger than dataset {len(vectors)}")
    key = _data_hash(
        (
            np.ascontiguousarray(vectors, dtype=np.float32).tobytes(),
            np.ascontiguousarray(queries, dtype=np.float32).tobytes(),
            str(k).encode(),
        )
    )
    cache = Path(cache_dir) / f"gt_{key}.npy" if cache_dir else None
    if cache is not None and cache.exists():
        return np.load(cache)

    out = np.empty((len(queries), k), dtype=np.int64)
    chunk = max(1, (1 << 20) // max(1, vectors.shape[0]))  # ~4 MB score matrix
    for start in range(0, len(queries), chunk):
        stop = min(start + chunk, len(queries))
        scores = queries[start:stop] @ vectors.T  # (q_chunk, n)
        out[start:stop] = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, out)
    return out
