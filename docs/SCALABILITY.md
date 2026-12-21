# Scalability (Phase 6F)

Everything below is **measured on this repo's harnesses**, in one environment, and every
number cites the results file it came from. Cells with no measurement say "not measured" —
nothing here is invented or extrapolated. `python -m benchmarks.report` renders
`reports/scalability/*.png` from the same files.

## Hardware and software environment

| item | value |
|---|---|
| CPU | Intel Xeon, 2 vCPU (cloud sandbox) |
| RAM | 3.9 GB |
| OS | Linux 5.10 (container), glibc 2.41 |
| Python / NumPy | 3.12.16 / 2.1.3 |
| faiss (baseline only) | faiss-cpu 1.16.1, single-threaded (`omp_set_num_threads(1)`) |
| locust | 2.48.0 |
| charts | matplotlib 3.9.2 (dev extra) |

Index benches: single process, `runs=2` (error bars = min/max across runs), k=10, dim=384,
200 held-out queries, clustered synthetic data (50 clusters, std=0.05, seed=42), M=16,
efConstruction=200. The load test ran with **full fakes** (`TRACERAG_LOAD_FULL_FAKES=true`;
this sandbox's torch is broken, so the real embedder cannot load): it measures
API + retrieval + fusion + rerank overhead plus a simulated 800 ms LLM latency, not
embedding compute. Client and server share the 2 vCPU host (documented in
docs/LOAD_TEST.md), so load numbers are comparative, not absolute.

## Measured results vs goals

| metric | goal (source) | measured | met? | source file |
|---|---|---|---|---|
| HNSW recall@10 vs brute | >= 0.95 (CLAUDE.md non-negotiable) | ef=50: 0.9995 @1k, 0.9980 @5k, 0.9960 @10k, 0.9895 @20k, 0.9500 @50k | met at every n (50k exactly at the line at ef=50) | `reports/index_bench/*/summary.csv` |
| HNSW speedup over brute at recall>=0.95 | none recorded | 0.08x @1k, 0.49x @5k, 1.44x @10k, 1.38x @20k, 2.65x @50k | crosses 1.0 between 5k and 10k | same CSVs, `speedup_vs_brute.png` |
| 6B acceptance: recall drop <= 0.5pp | OPTIMIZATION_LOG.md | 0.9915 before and after (identical graph) | met | `docs/OPTIMIZATION_LOG.md` |
| Sharded recall vs unsharded | sharded == unsharded (SHARDING.md) | 1.0000 for 1 and 2 shards | met | `reports/shard_bench/shard.csv` |
| Docs never straddle shards | SHARDING.md | 1000 chunks split 492/508, 0 cross-shard | met | `reports/shard_bench/shard.csv` |
| Load: warm p95 degradation | saturation = p95 > 2x single-user or err > 1% (LOAD_TEST.md) | warm: never (0% errors, p95 ~20 ms at 25 users); cold: error-driven at 10 users (2.6%) / 5 users (5.4%, 2 workers) | — | `reports/load_matrix/coldwarm/saturation.csv` |
| float32 vs int8 (RAM/recall/latency) | — | not measured (no int8 implementation exists) | — | — |

## ANN trade-off (the standard plot)

`reports/scalability/tradeoff_recall_latency.png` — one line per index, one panel per
dataset size; x-error bars are the min/max across runs.

- n=10k (`tradeoff_n10k/summary.csv`): HNSW recall 0.8775 / 0.9610 / 0.9960 / 0.9980 at
  ef 10/20/50/100 with p95 0.297 / 0.361 / 0.562 / 0.841 ms.
- n=20k (`tradeoff_n20k/summary.csv`): recall 0.7955 / 0.9230 / 0.9895 / 0.9955 with p95
  0.337 / 0.421 / 0.720 / 1.019 ms.
- Fixed ef degrades recall as n grows (ef=50: 0.9960 -> 0.9895 -> 0.9500 from 10k to 50k);
  ef must scale with n to hold a recall target.

## Scaling curves (log-log, measured points only)

`build_vs_n.png`, `ram_vs_n.png` — measured points only (no extrapolated point exists in
any results file; the dashed-extrapolation code path is exercised by unit test only).

| n | brute build (s) | HNSW build (s) | faiss_flat (s) | faiss_hnsw (s) | brute peak RSS (MB) | HNSW peak RSS (MB) |
|---|---|---|---|---|---|---|
| 1k | 0.003 | 1.302 | 0.001 | 0.064 | 64.0 | 76.0 |
| 5k | 0.010 | 10.107 | 0.008 | 0.587 | 101.4 | 125.7 |
| 10k | 0.027 | 20.094 | not measured | 1.330 | 161.8 | 176.4 |
| 20k | 0.083 | 40.680 | not measured | 3.150 | 235.3 | 254.0 |
| 50k | 0.288 | 127.572 | 0.092 | 11.451 | 356.0 | 449.8 |

Sources: `reports/index_bench/scaling_n1k|n5k|n50k` and `tradeoff_n10k|n20k`
`summary.csv` (ef=50 rows). On-disk size at 50k: brute 76.9 MB, HNSW 84.4 MB,
faiss HNSW 83.7 MB — the graph costs ~10% over flat storage.

## Our HNSW vs faiss HNSW (the gap)

`hnsw_vs_faiss.png`. At ef=50, n=50k: query p50 0.841 ms (ours) vs 0.158 ms (faiss),
5.3x; build 127.6 s vs 11.5 s, 11x. The gap is **language/runtime overhead in graph
traversal, not the algorithm** — our HNSW is pure Python + NumPy, single-threaded, while
faiss's C++ runs single-threaded for comparability. Latency parity is a C++/Rust core away
(geometry and construction are already the same; recall curves overlap at every n).

## Before/after optimization (Phase 6B)

`optimization_before_after.png`, parsed from the verification table in
`docs/OPTIMIZATION_LOG.md` (n=20k, ef=50): build 61.6 s -> 40.9 s (**-34%**), p50
0.666 -> 0.672 ms, recall@10 0.9915 unchanged.

## Load test

`load_throughput_p95.png`, `load_ram_workers.png`, from
`reports/load_matrix/coldwarm/matrix.csv` (users {1,5,10,25} x cold/warm x 800 ms
FakeLLM x workers {1,2}; 10 s discarded warmup + 30 s measured per cell).

- Cold cache: p50 pinned at ~807 ms (the simulated LLM floor) at every user count;
  throughput 0.30 -> 6.70 req/s from 1 to 25 users, 1 worker. No throughput cliff.
- Warm cache: p50 ~4-5 ms (LRU hit); p95 grows 12.0 -> 19.7 ms from 5 to 25 users.
  With 2 workers p95 is bimodal (~450 ms at 5 users): each uvicorn worker keeps a
  private LRU, so half the "warm" questions land on the cold worker — measured, and
  exactly the documented single-process cache caveat in docker/entrypoint.sh.
- RAM: 97 MB (1 worker) -> 228 MB (2 workers), ~2.3x, roughly per-process replica.
- Errors: warm cells 0%; cold cells 2.5-5.4% at users>=5 on this 2 vCPU host
  (client, server and locust share it). Saturation trigger everywhere is the error
  rate, never p95 (cold p95 stays within ~1.03x of single-user).

## Sharding (Phase 6E)

`sharding.png`, from `reports/shard_bench/shard.csv` (500 docs / 1000 chunks, BruteForce
shards, in-process clients): recall@10 vs unsharded 1.0000 for 1 and 2 shards; per-shard
RSS 0.8 MB -> 0.7 MB (index data halves per shard); router p50 1.12 -> 1.38 ms (fan-out
overhead on tiny in-process shards).

## Known limits — what I actually observed

1. **Small-n HNSW is slower than brute force** (0.08x at 1k, 0.49x at 5k): a NumPy
   matmul brute-force scan is extremely fast, and pure-Python graph traversal cannot
   win until ~10k+ vectors. The speedup at recall>=0.95 only reaches 2.65x at 50k.
2. **Build time is the real constraint**: 127.6 s for 50k vectors implies hours for 1M on
   this box; serving is fine, ingestion is the bottleneck.
3. **Recall needs ef to grow with n** at fixed M/efc (0.9960 @10k -> 0.9500 @50k at ef=50).
4. **faiss gap is language, not algorithm** (5.3x latency, 11x build at 50k).
5. **Per-process caches**: 2 uvicorn workers split the LRU and double RAM (~228 MB).
6. **The 2 vCPU host** saturates on transient connection errors at >= 5-10 concurrent
   users with cold traffic (2.5-5.4% errors) while p95 stays flat.
7. **Not measured**: int8/quantization (not implemented), n > 50k, faiss_flat at 10k/20k,
   real-embedder load behavior (broken torch in this sandbox), replication/rebalancing
   (out of scope per SHARDING.md).

## What I would do next at 10M+ vectors

- **C++/Rust core (or FAISS/nmslib) for the vector index**: the 6B log already shows the
  hot loops are graph traversal and insert; a native core with the same save format
  would remove the 5.3x latency and 11x build gap measured against faiss.
- **Disk-based indexes (DiskANN-style)**: 50k already costs ~84 MB of graph; 10M x 384d
  float32 vectors alone are ~15 GB, so SSD-backed graph storage with a small RAM frontier
  becomes mandatory, not optional.
- **Product quantization (PQ/OPQ)** for compressed vectors (int8 and beyond) — currently
  "not measured" because it does not exist here; at 10M it is the difference between
  15 GB and ~2-4 GB per replica.
- **Redis (or another shared cache) for the answer cache and rate limits**: the measured
  split-cache and per-process limiter behavior (see load test above) is exactly what a
  shared cache removes when scaling workers.
- **Replicated shards + autoscaling**: keep the 6E router (partial failures already
  degrade instead of erroring) and add replicas per shard behind the same fan-out, with
  autoscaling on measured saturation signals (the error-rate trigger that fired here).
- **Ingest pipeline as the scaling target**: batch/sharded builds with per-shard versioned
  swaps, since build time — not query time — is the measured bottleneck.

## Reproduction

```bash
make setup                                   # dev + bench extras (faiss, locust, psutil, matplotlib)
python -m benchmarks.run_index --dataset synthetic --n 1000 --dim 384 \
    --indexes brute,hnsw,faiss_flat,faiss_hnsw --ef 50 --queries 200 --runs 2 \
    --out reports/index_bench/scaling_n1k          # repeat per n in {5k,10k,20k,50k}
python -m benchmarks.run_index --dataset synthetic --n 10000 --dim 384 \
    --indexes brute,hnsw,faiss_hnsw --ef 10,20,50,100 --queries 200 --runs 2 \
    --out reports/index_bench/tradeoff_n10k       # and n=20000
python scripts/setup_loadtest_data.py              # corpus + index bundle + golden dev pool
TRACERAG_LOAD_FULL_FAKES=true python -m benchmarks.load.run_matrix \
    --api-key <key> --users 1 5 10 25 --classes cold warm --latencies 800 \
    --workers 1 2 --warmup 10 --duration 30 --out reports/load_matrix/coldwarm --yes
python -m benchmarks.shard_bench --n 500 --chunks-per 2 --queries 50
python -m benchmarks.report                        # writes reports/scalability/*.png
```
