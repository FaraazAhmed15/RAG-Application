"""Split an existing corpus + index bundle into N shard directories (Phase 6E).

Usage (host or one-off container):
    python -m tracerag.shard.split --db data/tracerag.db \
        --index-dir data/index --n-shards 2 --out data/shards

Each shard dir gets its own IndexBundle at <out>/shard-<i>/index: chunks are
routed by hash(doc_id) % n_shards so a document never straddles shards.
Vector rows are reused from the existing bundle files (no re-embedding);
BM25 is rebuilt per shard from the chunk texts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

from tracerag.index.bm25 import BM25Index
from tracerag.index.brute import BruteForceIndex
from tracerag.index.hnsw import HNSWIndex
from tracerag.index.persist import IndexBundle
from tracerag.ingest.store import Store
from tracerag.shard.shard import chunk_vid, doc_shard


def split_index(
    db_path: str,
    index_dir: str,
    n_shards: int,
    out_dir: str,
    m: int = 16,
    ef_construction: int = 200,
    ef_search: int = 64,
) -> list[str]:
    """Returns the bundle base path of every created shard."""
    if n_shards <= 0:
        raise ValueError("n_shards must be positive")
    with open(f"{index_dir}.manifest.json") as f:
        manifest: dict[str, Any] = json.load(f)
    vector_type = str(manifest["vector_type"])
    embedding_model = str(manifest["embedding_model"])

    # Reuse the stored vector rows directly (ids.npy + vecs.npy exist for both
    # BruteForceIndex and HNSWIndex); no re-embedding, no model download.
    vecs = np.load(f"{index_dir}.vector.vecs.npy").astype(np.float32)
    ids = np.load(f"{index_dir}.vector.ids.npy").astype(np.int64)
    row_by_vid = {int(vid): r for r, vid in enumerate(ids)}

    store = Store(db_path)
    chunks = list(store.iter_chunks())
    store.close()
    if len(chunks) != len(row_by_vid):
        raise RuntimeError(
            f"store has {len(chunks)} chunks but the index has {len(row_by_vid)} rows; "
            "rebuild the unsharded index first"
        )

    shard_chunks: list[list[Any]] = [[] for _ in range(n_shards)]
    for c in chunks:
        shard_chunks[doc_shard(c.doc_id, n_shards)].append(c)

    bases: list[str] = []
    for i, parts in enumerate(shard_chunks):
        if vector_type == "BruteForceIndex":
            vi: Any = BruteForceIndex()
        else:
            vi = HNSWIndex(m=m, ef_construction=ef_construction, ef_search=ef_search)
        ki = BM25Index()
        vids = [chunk_vid(c.id) for c in parts]
        rows = [row_by_vid[v] for v in vids]
        if rows:
            vi.add(vids, vecs[rows])
            ki.add(vids, [c.text for c in parts])
        base = f"{out_dir}/shard-{i}/index"
        os.makedirs(os.path.dirname(base), exist_ok=True)
        IndexBundle.save(base, vi, ki, embedding_model)
        bases.append(base)
        print(f"shard-{i}: {len(parts)} chunks, {len({c.doc_id for c in parts})} docs")
    total = sum(len(p) for p in shard_chunks)
    print(f"total chunks: {total} across {n_shards} shards")
    return bases


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Split a corpus+index into shard dirs")
    p.add_argument("--db", default="data/tracerag.db")
    p.add_argument("--index-dir", default="data/index", help="unsharded bundle base")
    p.add_argument("--n-shards", type=int, default=2)
    p.add_argument("--out", default="data/shards")
    p.add_argument("--m", type=int, default=16, help="HNSW M (when index is HNSW)")
    p.add_argument("--ef-construction", type=int, default=200)
    p.add_argument("--ef-search", type=int, default=64)
    args = p.parse_args(argv)
    split_index(
        args.db,
        args.index_dir,
        args.n_shards,
        args.out,
        args.m,
        args.ef_construction,
        args.ef_search,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
