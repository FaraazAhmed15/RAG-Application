"""SQLite-backed storage behind a small Store class (Postgres-swappable later)."""

import functools
import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Any, TypeVar, cast

from tracerag.types import Chunk, Document

SCHEMA_VERSION = 1


F = TypeVar("F", bound=Callable[..., Any])


def _locked(fn: F) -> F:
    """Serialize access: the API threadpool and the job worker share one Store."""

    @functools.wraps(fn)
    def wrapper(self: "Store", *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return fn(self, *args, **kwargs)

    return cast(F, wrapper)


class Store:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.RLock()
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()

    @_locked
    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                meta_json TEXT NOT NULL,
                ingested_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL REFERENCES documents(id),
                text TEXT NOT NULL,
                start INTEGER NOT NULL,
                end INTEGER NOT NULL,
                section TEXT NOT NULL,
                content_hash TEXT NOT NULL UNIQUE,
                meta_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS traces (
                query_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                api_key_id TEXT,
                question_redacted TEXT NOT NULL,
                answer_redacted TEXT NOT NULL,
                abstained INTEGER NOT NULL,
                abstain_reason TEXT,
                cache_hit INTEGER NOT NULL,
                total_latency_ms REAL NOT NULL,
                stage_latencies_json TEXT NOT NULL,
                retrieved_json TEXT NOT NULL,
                reranked_json TEXT NOT NULL,
                tokens_in INTEGER NOT NULL,
                tokens_out INTEGER NOT NULL,
                cost REAL NOT NULL,
                index_version TEXT NOT NULL,
                error TEXT
            );
            """
        )
        row = self.conn.execute("SELECT version FROM schema_version").fetchone()
        if row is None:
            self.conn.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
        self.conn.commit()

    @_locked
    def schema_version(self) -> int:
        row = self.conn.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
        return int(row["version"]) if row else SCHEMA_VERSION

    @_locked
    def add_document(self, doc: Document, content_hash: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO documents (id, source, content_hash, meta_json, ingested_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (
                doc.id,
                doc.source,
                content_hash,
                json.dumps(doc.meta),
                datetime.now(UTC).isoformat(),
            ),
        )
        self.conn.commit()

    @_locked
    def get_document_hash(self, doc_id: str) -> str | None:
        row = self.conn.execute(
            "SELECT content_hash FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
        return str(row["content_hash"]) if row else None

    @_locked
    def get_document_by_source(self, source: str) -> tuple[str, str] | None:
        """Returns (doc_id, content_hash) for a source path, if present."""
        row = self.conn.execute(
            "SELECT id, content_hash FROM documents WHERE source = ?", (source,)
        ).fetchone()
        return (str(row["id"]), str(row["content_hash"])) if row else None

    @_locked
    def list_documents(self) -> list[tuple[str, str]]:
        """All (doc_id, source) pairs."""
        rows = self.conn.execute("SELECT id, source FROM documents ORDER BY id").fetchall()
        return [(str(r["id"]), str(r["source"])) for r in rows]

    @_locked
    def delete_document(self, doc_id: str) -> None:
        self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        self.conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        self.conn.commit()

    @_locked
    def delete_document_chunks(self, doc_id: str) -> None:
        self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        self.conn.commit()

    @_locked
    def add_chunks(self, chunks: list[Chunk]) -> int:
        added = 0
        for c in chunks:
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO chunks"
                " (id, doc_id, text, start, end, section, content_hash, meta_json)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    c.id,
                    c.doc_id,
                    c.text,
                    c.start,
                    c.end,
                    c.section,
                    str(c.meta["content_hash"]),
                    json.dumps(c.meta),
                ),
            )
            added += cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
        self.conn.commit()
        return added

    @_locked
    def has_content_hash(self, content_hash: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM chunks WHERE content_hash = ?", (content_hash,)
        ).fetchone()
        return row is not None

    @_locked
    def iter_content_hashes(self) -> Iterator[str]:
        for row in self.conn.execute("SELECT content_hash FROM chunks"):
            yield str(row["content_hash"])

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> Chunk:
        meta: dict[str, Any] = json.loads(row["meta_json"])
        return Chunk(
            id=row["id"],
            doc_id=row["doc_id"],
            text=row["text"],
            start=int(row["start"]),
            end=int(row["end"]),
            section=row["section"],
            meta=meta,
        )

    @_locked
    def get_chunk(self, chunk_id: str) -> Chunk | None:
        row = self.conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        return self._row_to_chunk(row) if row else None

    @_locked
    def get_chunks(self, ids: list[str]) -> list[Chunk]:
        out = []
        for cid in ids:
            c = self.get_chunk(cid)
            if c is not None:
                out.append(c)
        return out

    @_locked
    def iter_chunks(self) -> Iterator[Chunk]:
        for row in self.conn.execute("SELECT * FROM chunks ORDER BY id"):
            yield self._row_to_chunk(row)

    @_locked
    def count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
        return int(row["n"])

    @_locked
    def add_trace(self, record: dict[str, Any]) -> None:
        """Insert one API trace row (redacted text only; never raw API keys)."""
        self.conn.execute(
            "INSERT OR REPLACE INTO traces"
            " (query_id, created_at, api_key_id, question_redacted, answer_redacted,"
            "  abstained, abstain_reason, cache_hit, total_latency_ms,"
            "  stage_latencies_json, retrieved_json, reranked_json,"
            "  tokens_in, tokens_out, cost, index_version, error)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record["query_id"],
                record["created_at"],
                record.get("api_key_id"),
                record["question_redacted"],
                record["answer_redacted"],
                int(record["abstained"]),
                record.get("abstain_reason"),
                int(record["cache_hit"]),
                float(record["total_latency_ms"]),
                json.dumps(record["stage_latencies"]),
                json.dumps(record["retrieved"]),
                json.dumps(record["reranked"]),
                int(record["tokens_in"]),
                int(record["tokens_out"]),
                float(record["cost"]),
                record["index_version"],
                record.get("error"),
            ),
        )
        self.conn.commit()

    @_locked
    def get_trace(self, query_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM traces WHERE query_id = ?", (query_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["abstained"] = bool(d["abstained"])
        d["cache_hit"] = bool(d["cache_hit"])
        d["stage_latencies"] = json.loads(d.pop("stage_latencies_json"))
        d["retrieved"] = json.loads(d.pop("retrieved_json"))
        d["reranked"] = json.loads(d.pop("reranked_json"))
        return d

    @_locked
    def close(self) -> None:
        self.conn.close()
