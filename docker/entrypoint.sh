#!/bin/sh
# Pre-start checks, then launch uvicorn.
set -eu

# Workers: default 1. More workers = each process loads its OWN copy of the
# HNSW index in RAM, and the in-process rate limiter (token bucket) and the
# in-process LRU answer cache are NOT shared, so capacity and hit rate both
# drop. Scale horizontally (more containers) instead of vertically.
WORKERS="${TRACERAG_UVICORN_WORKERS:-1}"

fail() { echo "entrypoint: $1" >&2; exit 1; }

# 1) required env vars
[ -n "${TRACERAG_API_KEYS:-}" ] || fail "TRACERAG_API_KEYS is required (comma-separated API keys)"
# 2) role: api (default) | shard (Phase 6E, docker-compose.shards.yml)
ROLE="${TRACERAG_ROLE:-api}"

case "${TRACERAG_INDEX_DIR:-/data/index}" in
  /*) IDX_DIR="${TRACERAG_INDEX_DIR}" ;;
  *)  IDX_DIR="/data/index" ;;
esac

if [ "$ROLE" = "shard" ]; then
  # Shard server: own bundle (INDEX_DIR is the bundle base), internal key auth.
  [ -n "${TRACERAG_INTERNAL_API_KEY:-}" ] || fail "TRACERAG_INTERNAL_API_KEY is required for role=shard"
  # bundle saves <base>.manifest.json next to <base>.vector.vecs.npy
  [ -f "${IDX_DIR}.manifest.json" ] || \
    fail "no bundle manifest at ${IDX_DIR}.manifest.json - split the corpus first (tracerag.shard.split)"
  echo "entrypoint: starting shard (index_base=${IDX_DIR})"
  exec uvicorn tracerag.shard.server:app --host 0.0.0.0 --port "${TRACERAG_PORT:-8001}" --workers 1
fi

# --- api role (normal router or sharded router) ---
if [ -z "${TRACERAG_SHARDS:-}" ]; then
  # local index required (bundle files live at <INDEX_DIR>.manifest.json etc.)
  [ -f "${IDX_DIR}.manifest.json" ] || \
    fail "no bundle manifest at ${IDX_DIR}.manifest.json - run ingest first (POST /ingest) or mount the index volume"
else
  echo "entrypoint: sharded mode (router -> ${TRACERAG_SHARDS}); local index not used"
fi

echo "entrypoint: starting api (workers=${WORKERS}, index_dir=${IDX_DIR})"
exec uvicorn tracerag.api.main:app --host 0.0.0.0 --port "${TRACERAG_PORT:-8000}" --workers "${WORKERS}"
