"""HNSW approximate nearest neighbor index, implemented from scratch.

Follows Malkov & Yashunin 2016: hierarchical layers, greedy descent with
ef=1, and the neighbor-selection heuristic (Algorithm 4). Distances are
cosine: vectors are L2-normalized on add, so dist = 1 - dot(q, v) and
similarity = dot(q, v).

Phase 6B storage: neighbor lists live in preallocated int32 arrays (layer 0
shape [capacity, 2m+1], higher layers [capacity, m+1] in a per-level dict)
plus an int32 degree array per layer; capacity grows by doubling. The
save/load JSON format is unchanged (links reconstructed on save), so old
index files still load.
"""

import heapq
import json
import math
import random
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from tracerag.index.embedder import l2_normalize

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int32]


class HNSWIndex:
    def __init__(
        self, m: int = 16, ef_construction: int = 200, ef_search: int = 64, seed: int = 42
    ) -> None:
        self.m = m
        self._efc = ef_construction
        self._efs = ef_search
        self._m0 = 2 * m
        self._ml = 1.0 / math.log(m)
        self._rng = random.Random(seed)
        self._seed = seed

        self._vbuf: FloatArray = np.zeros((0, 1), dtype=np.float32)
        self._vn = 0  # live rows in _vbuf
        self._ids: list[int] = []
        self._pos: dict[int, int] = {}  # external id -> position
        self._levels: list[int] = []
        # Phase 6B (b): preallocated neighbor arrays + degree arrays.
        # layer 0: [cap, m0+1]; layer>0 (lazy): [cap, m+1]; row width = cap+1
        # so one append may transiently exceed the degree cap before _shrink.
        self._cap = 0
        self._nbrs0: IntArray = np.zeros((0, self._m0 + 1), dtype=np.int32)
        self._deg0: IntArray = np.zeros(0, dtype=np.int32)
        self._hi: dict[int, tuple[IntArray, IntArray]] = {}
        self._entry = -1
        self._max_level = -1
        self._dim: int | None = None

    # -- helpers -----------------------------------------------------------

    def _ensure_cap(self, min_rows: int) -> None:
        if min_rows <= self._cap:
            return
        new_cap = max(1024, self._cap)
        while new_cap < min_rows:
            new_cap *= 2
        nbrs0 = np.zeros((new_cap, self._m0 + 1), dtype=np.int32)
        deg0 = np.zeros(new_cap, dtype=np.int32)
        if self._cap:
            nbrs0[: self._cap] = self._nbrs0
            deg0[: self._cap] = self._deg0
        self._nbrs0, self._deg0 = nbrs0, deg0
        grown: dict[int, tuple[IntArray, IntArray]] = {}
        for lv, (nbrs, deg) in self._hi.items():
            nn = np.zeros((new_cap, self.m + 1), dtype=np.int32)
            nd = np.zeros(new_cap, dtype=np.int32)
            nn[: self._cap] = nbrs
            nd[: self._cap] = deg
            grown[lv] = (nn, nd)
        self._hi = grown
        if self._dim is not None:
            vbuf = np.zeros((new_cap, self._dim), dtype=np.float32)
            vbuf[: self._vn] = self._vbuf[: self._vn]
            self._vbuf = vbuf
        self._cap = new_cap

    @property
    def _vecs(self) -> FloatArray:
        """Live rows of the preallocated buffer (Phase 6B (d): a view, no copy)."""
        return self._vbuf[: self._vn]

    def _level_arrays(self, level: int) -> tuple[IntArray, IntArray] | None:
        if level == 0:
            return self._nbrs0, self._deg0
        return self._hi.get(level)

    def _neighbors(self, c: int, level: int) -> list[int]:
        arrays = self._level_arrays(level)
        if arrays is None:
            return []
        nbrs, deg = arrays
        out: list[int] = nbrs[c, : int(deg[c])].tolist()
        return out

    def _write_links(self, pos: int, level: int, positions: list[int]) -> None:
        arrays = self._level_arrays(level)
        if arrays is None:  # first node reaching this level: allocate lazily
            self._hi[level] = (
                np.zeros((self._cap, self.m + 1), dtype=np.int32),
                np.zeros(self._cap, dtype=np.int32),
            )
            arrays = self._hi[level]
        nbrs, deg = arrays
        nbrs[pos, : len(positions)] = positions
        deg[pos] = len(positions)

    def _append_nbr(self, level: int, p: int, pos: int) -> None:
        if level == 0:
            nbrs, deg = self._nbrs0, self._deg0
        else:
            nbrs, deg = self._hi[level]  # exists: p has this level
        dp = int(deg[p])
        nbrs[p, dp] = pos
        deg[p] = dp + 1

    def _dist_many(self, q: FloatArray, positions: Sequence[int]) -> list[float]:
        # Phase 6B (a): one matrix-vector product per expansion (fancy-index
        # gather + BLAS gemv), then .tolist() so the hot heap loop compares
        # CPython floats, not boxed numpy scalars. NOTE: len() guard, never
        # `not positions` — bool(np.array([0])) is False and would drop node 0.
        if len(positions) == 0:
            return []
        sims = self._vecs[list(positions)] @ q
        out: list[float] = (1.0 - sims).tolist()
        return out

    def _random_level(self) -> int:
        return int(-math.log(max(self._rng.random(), 1e-12)) * self._ml)

    # -- core: layer search (Algorithm 2) ----------------------------------

    def _search_layer(
        self, q: FloatArray, entry_points: list[int], ef: int, level: int
    ) -> list[tuple[float, int]]:
        """Return up to ef (dist, pos) pairs, closest first.

        Phase 6B (c): epoch-stamped visited array REVERTED after measurement —
        five numpy ops per expansion (gather/compare/filter/scatter/tolist)
        cost more than the small-set hashing for <=2m neighbors; see
        docs/OPTIMIZATION_LOG.md. The set stays.
        """
        visited = set(entry_points)
        d0 = self._dist_many(q, entry_points)
        cand: list[tuple[float, int]] = []  # min-heap on dist
        best: list[tuple[float, int]] = []  # max-heap via negated dist, size <= ef
        for p, d in zip(entry_points, d0, strict=True):
            heapq.heappush(cand, (d, p))
            heapq.heappush(best, (-d, p))
        while len(best) > ef:
            heapq.heappop(best)

        worst = -best[0][0]  # Phase 6B (e): cached; recomputed only when best mutates
        while cand:
            d_c, c = heapq.heappop(cand)
            if d_c > worst and len(best) >= ef:
                break
            nbrs = [n for n in self._neighbors(c, level) if n not in visited]
            if not nbrs:
                continue
            visited.update(nbrs)
            d_nbrs = self._dist_many(q, nbrs)
            for n, d_n in zip(nbrs, d_nbrs, strict=True):
                if d_n < worst or len(best) < ef:
                    heapq.heappush(cand, (d_n, n))
                    heapq.heappush(best, (-d_n, n))
                    if len(best) > ef:
                        heapq.heappop(best)
                        worst = -best[0][0]
                    else:  # best still under ef: root may now be the pushed node
                        worst = max(worst, d_n)
        return sorted((-nd, p) for nd, p in best)

    # -- neighbor selection heuristic (Algorithm 4) -------------------------

    def _select_neighbors(self, cands: list[tuple[float, int]], m: int) -> list[tuple[float, int]]:
        """Keep a candidate only if closer to q than to every selected neighbor.

        Phase 6B (a): REVERTED gather+gemv vectorization after measurement —
        with m<=16 selected and dim 384, per-pair numpy dots beat the extra
        gather allocation + ufunc overhead (see docs/OPTIMIZATION_LOG.md).
        Kept: early-exit order (reject fast on clustered data).
        """
        cands = sorted(cands)
        selected: list[tuple[float, int]] = []
        for d_c, c in cands:
            if len(selected) >= m:
                break
            ok = True
            for _d_s, s in selected:
                d_cs = 1.0 - float(self._vecs[c] @ self._vecs[s])
                if d_cs < d_c:
                    ok = False
                    break
            if ok:
                selected.append((d_c, c))
        return selected

    def _shrink(self, q_pos: int, level: int) -> None:
        """Re-select neighbors of q_pos with the heuristic if over degree cap."""
        cap = self._m0 if level == 0 else self.m
        nbrs = self._neighbors(q_pos, level)
        if len(nbrs) <= cap:
            return
        d_nb = self._dist_many(self._vecs[q_pos], nbrs)
        cands = list(zip(d_nb, nbrs, strict=True))
        self._write_links(q_pos, level, [p for _d, p in self._select_neighbors(cands, cap)])

    # -- insertion (Algorithm 1) --------------------------------------------

    def _add_one(self, pos: int) -> None:
        q = self._vecs[pos]
        level = self._levels[pos]
        if self._entry < 0:  # first element
            self._entry = pos
            self._max_level = level
            return
        ep = self._entry
        # greedy descent from top to layer above the new node's top
        for lc in range(self._max_level, level, -1):
            ep = self._search_layer(q, [ep], 1, lc)[0][1]
        for lc in range(min(level, self._max_level), -1, -1):
            found = self._search_layer(q, [ep], self._efc, lc)
            selected = self._select_neighbors(found, self.m)
            self._write_links(pos, lc, [p for _d, p in selected])
            for _d, p in selected:
                self._append_nbr(lc, p, pos)
                self._shrink(p, lc)
            ep = found[0][1]
        if level > self._max_level:
            self._max_level = level
            self._entry = pos

    # -- VectorIndex API -----------------------------------------------------

    def add(self, ids: Sequence[int], vecs: NDArray[np.float32]) -> None:
        v = np.asarray(vecs, dtype=np.float32)
        if v.ndim == 1:
            v = v.reshape(1, -1)
        if v.shape[0] == 0:
            return
        if self._dim is None:
            self._dim = int(v.shape[1])
            self._vbuf = np.zeros((0, self._dim), dtype=np.float32)
            self._vn = 0
        if v.shape[1] != self._dim:
            raise ValueError(f"dim mismatch: {v.shape[1]} != {self._dim}")
        v = l2_normalize(v)
        self._ensure_cap(len(self._ids) + len(v))
        for ext_id, row in zip(ids, v, strict=True):
            if int(ext_id) in self._pos:
                raise ValueError(f"duplicate id {ext_id}")
            pos = len(self._ids)
            self._vbuf[pos] = row  # Phase 6B (d): no per-insert reallocation
            self._vn = pos + 1
            self._ids.append(int(ext_id))
            self._pos[int(ext_id)] = pos
            self._levels.append(self._random_level())
            self._add_one(pos)

    def search(self, q: NDArray[np.float32], k: int) -> list[tuple[int, float]]:
        if k <= 0 or self._entry < 0:
            return []
        qv = l2_normalize(np.asarray(q, dtype=np.float32).reshape(1, -1))[0]
        ep = self._entry
        for lc in range(self._max_level, 0, -1):
            ep = self._search_layer(qv, [ep], 1, lc)[0][1]
        ef = max(self._efs, k)
        found = self._search_layer(qv, [ep], ef, 0)
        return [(self._ids[p], -d) for d, p in found[:k]]  # score = similarity

    # -- persistence ---------------------------------------------------------

    def _links_as_dicts(self) -> list[dict[int, list[int]]]:
        out: list[dict[int, list[int]]] = []
        for p in range(len(self._ids)):
            levels: dict[int, list[int]] = {}
            for lv in range(self._levels[p] + 1):
                levels[lv] = self._neighbors(p, lv)
            out.append(levels)
        return out

    def save(self, path: str) -> None:
        np.save(f"{path}.vecs.npy", self._vecs)
        meta = {
            "m": self.m,
            "ef_construction": self._efc,
            "ef_search": self._efs,
            "seed": self._seed,
            "ids": self._ids,
            "levels": self._levels,
            "links": {
                str(p): {str(lv): ns for lv, ns in link.items()}
                for p, link in enumerate(self._links_as_dicts())
            },
            "entry": self._entry,
            "max_level": self._max_level,
            "dim": self._dim,
        }
        with open(f"{path}.meta.json", "w") as f:
            json.dump(meta, f)

    @classmethod
    def load(cls, path: str) -> "HNSWIndex":
        with open(f"{path}.meta.json") as f:
            meta = json.load(f)
        idx = cls(
            m=meta["m"],
            ef_construction=meta["ef_construction"],
            ef_search=meta["ef_search"],
            seed=meta["seed"],
        )
        idx._vbuf = np.load(f"{path}.vecs.npy").astype(np.float32)
        idx._vn = len(idx._vbuf)
        idx._dim = int(idx._vbuf.shape[1]) if idx._vbuf.size else int(meta["dim"])
        idx._ids = [int(i) for i in meta["ids"]]
        idx._pos = {i: p for p, i in enumerate(idx._ids)}
        idx._levels = [int(lv) for lv in meta["levels"]]
        idx._ensure_cap(len(idx._ids))
        for p, link in enumerate(meta["links"].values()):
            for lv_s, ns in link.items():
                idx._write_links(p, int(lv_s), [int(n) for n in ns])
        idx._entry = int(meta["entry"])
        idx._max_level = int(meta["max_level"])
        return idx

    # -- introspection (tests) ------------------------------------------------

    def levels_links(self) -> list[dict[int, list[int]]]:
        return self._links_as_dicts()
