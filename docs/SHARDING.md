# Sharding (Phase 6E)

Split the corpus into N shards so each shard's index fits smaller / can serve
independently, and one shard failing only degrades (never kills) a query.

## Design

- **Partition by document**: `shard = sha256(doc_id) % n_shards`. All chunks of a
  document live on one shard, so a document never straddles shards.
- **Each shard** owns its own vector index, BM25 index and chunk-store slice
  (`ShardService`, `src/tracerag/shard/shard.py`).
- **Router** (`ShardedRetriever`, `src/tracerag/shard/router.py`) fans each query
  out to all shards in parallel (`ThreadPoolExecutor`) with one shared
  per-shard timeout, then merges. It implements the same `search(query, k, mode)`
  contract as `HybridRetriever`, so `RAGPipeline` works unchanged.
- **Vector merge**: cosine scores are comparable across shards, so merged
  ranking = global top-k by score (ties by id, same TopK rules).
- **BM25 merge**: per-shard BM25 scores are NOT comparable (each shard has its
  own N, avgdl, idf). Fix: the router first collects global stats (N, avgdl, df
  for the query terms) from all shards, merges them (`merge_stats`), caches the
  merged stats keyed by a version counter, and passes them into every shard's
  BM25 scoring. `BM25Index.search` gains an optional `global_stats` parameter;
  with none given it behaves exactly as before. With global stats the sharded
  BM25 ranking equals the unsharded one.
- **Fusion**: merged vector + BM25 lists are fused with the existing RRF.
- **Failure handling**: a shard that times out or errors is skipped; the query
  returns healthy-shard results with `partial=True` and the failed shard ids in
  the result. Shard failures are counted in `tracerag_shard_failures_total`.
  A stats fan-out failure only degrades global stats (documented approximation).

## Pieces

- `shard/shard.py`: `ShardService` (search/stats), `doc_shard`, `chunk_vid`.
- `shard/router.py`: `ShardClient` protocol, `DirectShardClient` (in-process,
  tests), `HTTPShardClient` (stdlib urllib, no new dependency), `ShardedRetriever`.
- `shard/server.py`: FastAPI app with plain `def` endpoints `POST /internal/search`
  and `POST /internal/stats`, auth via `X-Internal-Key` from
  `TRACERAG_INTERNAL_API_KEY`.
- `shard/split.py`: CLI splitting an existing corpus+index into N shard dirs by
  doc hash (`python -m tracerag.shard.split`).
- `docker-compose.shards.yml`: router (normal API, `TRACERAG_SHARDS` set) + 2
  shard containers sharing the tracerag image. Entry: `TRACERAG_ROLE=shard`.

## NOT covered

Replication, rebalancing, resharding without a full rebuild, and consistency
during ingest (shards are read-only at query time; ingests rebuild shards via
the split tool). Single-router = single point of failure.
