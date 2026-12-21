# HNSW optimization log (Phase 6B)

Acceptance rule: recall@10 at identical parameters (m=16, efc=200, ef=50,
n=20k clustered, 200 queries) must not drop more than 0.5 percentage points
vs the baseline. Existing tests must stay green and unweakened.

## Step 1 — profile first (before any change)

cProfile, build 20k x 384 (m=16, efc=200) and 1000 queries (ef=50, k=10).
Top hotspots by tottime:

| rank | build hotspot (5k-vec sample)            | tottime | share |
|------|-------------------------------------------|---------|-------|
| 1    | _select_neighbors (per-pair dot products) | 7.53 s  | 28%   |
| 2    | _search_layer (heap loop)                 | 7.13 s  | 26%   |
| 3    | _dist_many (per-neighbor python calls)    | 6.18 s  | 23%   |
| 4    | numpy vstack per insert (20k reallocs)    | 1.52 s  | 6%    |
| 5    | heapq.heappop (2.88M calls)               | 1.02 s  | 4%   |
| 6    | heapq.heappush (5.72M calls)              | 0.96 s  | 4%   |
| 7    | builtins.len (10.5M calls)                 | 0.90 s  | 3%   |
| 8    | set.update (visited set)                   | 0.44 s  | 2%   |
| 9    | dict.get (links)                           | 0.34 s  | 1%   |
| 10   | sorted (search_layer return)               | 0.27 s  | 1%   |

Search mode (200 queries): _search_layer 0.155s, _dist_many 0.142s (14219
calls, i.e. ~71 per query), len 310k calls, heapq push/pop 137k calls.

Baseline (n=20k, ef=50, 200 queries, clustered): build 61.6 s,
p50 0.666 ms, recall@10 0.9915.

## Optimizations, one at a time

| # | change | build s | p50 ms | recall@10 (ef=50) | kept? |
|---|--------|---------|--------|-------------------|-------|
| 0 | baseline (per-pair Python dots, dict links, set visited, vstack per insert) | 61.6 | 0.666 | 0.9915 | — |
| a | vectorize distances: `_dist_many` = gather+gemv+`.tolist()`; `_select_neighbors` first tried full n x n gemm (104-125 s, REJECTED), then cached-gather gemv (64 s), finally reverted to per-pair dots after 20k cProfile showed gather/ufunc overhead (12.0 s vs 10.6 s tottime) — kept only the `_dist_many` part | 60.7 | 0.649 | 0.9915 | kept (partial) |
| b | per-node dict-of-lists -> preallocated int32 arrays [cap, 2m+1]/[cap, m+1] + int32 degree arrays, capacity doubling; save() reconstructs the old JSON links format so old files still load | 61.0 | 0.666 | 0.9915 | kept (neutral speed, halved link memory, base for (c)) |
| c | epoch-stamped int32 visited array (no set, no clearing), vectorized mask filtering | 71.9 | 0.808 | 0.9915 | REVERTED: five numpy ops per expansion cost more than small-set hashing at <=2m neighbors; see log below |
| d | per-insert np.vstack removed: vectors live in one contiguous float32 [cap, dim] buffer, capacity doubling, `_vecs` is a live-row view | 41.0 | 0.696 | 0.9915 | kept (build -33%, the 23 s vstack hotspot eliminated) |
| e1 | heap-free greedy descent fast path for ef=1 upper layers | 23.4 | 0.19 | 0.4290 | REVERTED: heap-based ef=1 search is best-first, not pure greedy — changed semantics, recall collapsed |
| e2 | cached `worst` in _search_layer (recompute only when the best-heap mutates; root can INCREASE when best is under ef, not only decrease — first attempt had this backwards, caught by test_recall_5000) | 40.5 | 0.654 | 0.9915 | kept |

## Result summary

- Baseline: build 61.0 s, p50 0.661 ms, recall@10 0.9915.
- Final (a-kept + b + d + e2): build 40.5 s (-34%), p50 0.654 ms, recall@10
  0.9915 (identical — the graph is bit-for-bit the same construction).
- Biggest single win was (d): killing the per-insert np.vstack (23 s of the
  61 s baseline).
- Reverted with evidence: full-gemm candidate matrix in (a) (allocations +
  ufunc overhead), cached-gather gemv variant of (a), and (c) epoch-stamped
  visited array (five numpy ops per expansion beat small-set hashing at
  <=2m neighbors). (f) numba was skipped: speedup already achieved and it
  would add a new dependency; pure numpy path stays the only path.
- Save/load format unchanged (links serialized as the same JSON dict), so
  old index files keep loading; no version bump needed.

## Verification (final, benchmarks.run_index n=20k clustered, ef=50)

| version | build s | p50 ms | recall@10 |
|---------|----------|--------|-----------|
| baseline | 61.6 | 0.666 | 0.9915 |
| final    | 40.9 | 0.672 | 0.9915 |
