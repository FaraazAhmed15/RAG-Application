# Architecture

## Flow
Ingest: file -> parse -> chunk (+metadata) -> dedup -> embed (batch) -> store chunks (SQL) + add vectors (HNSW) + terms (BM25).
Query: question -> cache lookup -> [vector search (HNSW) || keyword search (BM25)] -> RRF fusion -> rerank top-N -> prompt w/ citations -> LLM -> answer + sources -> log trace.
Eval: golden questions -> run query path with tracing -> metrics + failure label -> report.

## Interfaces (do not change signatures silently)
```python
class Chunker(Protocol):
    def chunk(self, doc: Document) -> list[Chunk]: ...
class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...   # (n, d) float32, L2-normalized
class VectorIndex(Protocol):
    def add(self, ids: list[int], vecs: np.ndarray) -> None: ...
    def search(self, q: np.ndarray, k: int) -> list[tuple[int, float]]: ...  # (id, score) desc
    def save(self, path: str) -> None: ...
    @classmethod
    def load(cls, path: str) -> "VectorIndex": ...
class KeywordIndex(Protocol):
    def add(self, ids: list[int], texts: list[str]) -> None: ...
    def search(self, query: str, k: int) -> list[tuple[int, float]]: ...
class Reranker(Protocol):
    def rerank(self, query: str, cands: list[Chunk], k: int) -> list[tuple[Chunk, float]]: ...
class LLM(Protocol):
    def generate(self, prompt: str, **kw) -> LLMResult: ...   # text, tokens_in, tokens_out, cost
```
Implementations: `BruteForceIndex`, `HNSWIndex` both satisfy `VectorIndex` (swap via config).

## Core types
`Document(id, source, text, meta)`, `Chunk(id, doc_id, text, start, end, section, meta)`, `Trace(query_id, stages{name: ms}, retrieved_ids, reranked_ids, answer, citations, cost)`.

## Storage
- SQL: documents, chunks, traces, eval_runs. Vectors: numpy memmap + HNSW graph file. BM25: serialized postings.
- Index version id stored with every trace (needed for cache keys and reproducible evals).

## Config (config.py, env-overridable)
embedding_model, chunk_size/overlap, hnsw{M, ef_construction, ef_search}, bm25{k1, b}, retrieve_k=50, rerank_k=5, rrf_k=60, cache_size, llm_name.

## Cross-cutting
Typed settings, structured JSON logs, request ids, timeouts + retries on LLM calls, graceful "insufficient evidence" path.
