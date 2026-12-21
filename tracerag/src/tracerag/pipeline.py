"""End-to-end RAG pipeline with full tracing (Phase 3C).

Trace contract (stable; Phase 4 eval depends on these names):
- query_id: uuid4 hex for the question
- stages: per-stage latency ms; keys subset of {embed, vector, bm25, fuse, rerank, llm}
- retrieved_ids / reranked_ids: chunk id strings, best-first
- vector_ranks / bm25_ranks: chunk id -> 1-based rank in each source ranking
- rerank_scores: chunk id -> reranker score
- prompt_tokens, answer, citations, cost
- abstain_reason: None, or one of blocked_input / low_retrieval_confidence /
  llm_unavailable / empty_candidates
- cache_hit, index_version, mode, output_flag
"""

import json
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace

from tracerag.config import Settings
from tracerag.generation.guardrails import check_input, check_output, redact_pii
from tracerag.generation.llm import LLMUnavailable
from tracerag.generation.prompts import build_prompt, parse_answer
from tracerag.index.cache import LRUCache, cache_key
from tracerag.interfaces import LLM, Reranker
from tracerag.obs import metrics
from tracerag.obs.logging import log_query_completed
from tracerag.retrieval.hybrid import HybridResult, HybridRetriever
from tracerag.retrieval.rerank import NoOpReranker
from tracerag.types import Chunk, Trace

logger = logging.getLogger("tracerag")


@dataclass
class RAGResult:
    answer: str
    abstained: bool
    citations: list[str]
    trace: Trace
    reason: str | None = None


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: Reranker,
        llm: LLM,
        cache: LRUCache,
        settings: Settings,
        chunk_lookup: Callable[[int], Chunk | None],
        index_version: str = "",
    ) -> None:
        self._retriever = retriever
        self._reranker = reranker
        self._llm = llm
        self._cache = cache
        self._settings = settings
        self._lookup = chunk_lookup
        self._index_version = index_version

    def _cid(self, i: int) -> str:
        c = self._lookup(i)
        return c.id if c is not None else str(i)

    def _trace(self, question: str, result: RAGResult, redact: bool = True) -> None:
        trace = result.trace
        payload = {
            "question": redact_pii(question) if redact else question,
            "trace": {
                "query_id": trace.query_id,
                "stages": trace.stages,
                "retrieved_ids": trace.retrieved_ids,
                "reranked_ids": trace.reranked_ids,
                "answer": redact_pii(trace.answer) if redact else trace.answer,
                "citations": trace.citations,
                "cost": trace.cost,
                "abstain_reason": trace.abstain_reason,
                "cache_hit": trace.cache_hit,
                "index_version": trace.index_version,
                "mode": trace.mode,
            },
        }
        # Phase 5C: one structured query_completed event + metrics, once per answer
        log_query_completed(logger, trace)
        metrics.record_trace(trace)
        logger.info(json.dumps(payload))

    def answer(
        self,
        question: str,
        mode: str = "hybrid",
        top_k: int = 5,
        rerank: bool = True,
    ) -> RAGResult:
        trace = Trace(
            query_id=uuid.uuid4().hex,
            stages={},
            retrieved_ids=[],
            reranked_ids=[],
            answer="",
            citations=[],
            cost=0.0,
            index_version=self._index_version,
            mode=mode,
        )

        # 1. input guardrails
        guard = check_input(question)
        if guard.action == "block":
            trace.abstain_reason = f"blocked_input:{guard.reason}"
            result = RAGResult("", True, [], trace, trace.abstain_reason)
            self._trace(question, result)
            return result

        # 2. cache lookup
        key = cache_key(question, mode, top_k, self._index_version)
        cached = self._cache.get(key)
        if cached is not None:
            hit: RAGResult = cached  # type: ignore[assignment]
            hit_trace = replace(hit.trace, stages={}, cache_hit=True)
            hit_result = RAGResult(hit.answer, hit.abstained, hit.citations, hit_trace, hit.reason)
            self._trace(question, hit_result)
            return hit_result

        # 3. retrieve
        hy: HybridResult = self._retriever.search(question, self._settings.retrieve_k, mode)
        trace.stages.update(hy.timings)
        chunks = [self._lookup(i) for i in hy.ids]
        pairs = [(c, hy.scores[j]) for j, c in enumerate(chunks) if c is not None]
        trace.retrieved_ids = [c.id for c, _s in pairs]
        trace.vector_ranks = {self._cid(i): r for i, r in hy.vector_ranks.items()}
        trace.bm25_ranks = {self._cid(i): r for i, r in hy.bm25_ranks.items()}

        if not pairs:
            trace.abstain_reason = "empty_candidates"
            result = RAGResult("", True, [], trace, trace.abstain_reason)
            self._cache.put(key, result)
            self._trace(question, result)
            return result

        # 4. rerank (rerank_k)
        t0 = time.perf_counter()
        if rerank:
            ranked = self._reranker.rerank(
                question, [c for c, _s in pairs], self._settings.rerank_k
            )
        else:
            ranked = NoOpReranker().rerank(
                question, [c for c, _s in pairs], self._settings.rerank_k
            )
        trace.stages["rerank"] = (time.perf_counter() - t0) * 1000
        trace.reranked_ids = [c.id for c, _s in ranked]
        trace.rerank_scores = {c.id: s for c, s in ranked}

        # 5. evidence gate
        best = max((s for _c, s in ranked), default=0.0)
        if best < self._settings.min_evidence_score:
            trace.abstain_reason = "low_retrieval_confidence"
            result = RAGResult("", True, [], trace, trace.abstain_reason)
            self._cache.put(key, result)
            self._trace(question, result)
            return result

        # 6. prompt + LLM
        prompt = build_prompt(
            question, [c for c, _s in ranked], self._settings.context_token_budget
        )
        trace.prompt_tokens = len(prompt.split())
        t1 = time.perf_counter()
        try:
            llm_out = self._llm.generate(prompt)
        except LLMUnavailable:
            trace.stages["llm"] = (time.perf_counter() - t1) * 1000
            metrics.record_llm_error()
            trace.abstain_reason = "llm_unavailable"
            result = RAGResult("", True, [], trace, trace.abstain_reason)
            self._cache.put(key, result)
            self._trace(question, result)
            return result
        trace.stages["llm"] = (time.perf_counter() - t1) * 1000

        # 7. parse + output check
        parsed = parse_answer(llm_out.text, [c for c, _s in ranked])
        trace.answer = parsed.text
        trace.citations = parsed.citations
        trace.cost = llm_out.cost
        trace.tokens_out = llm_out.tokens_out
        out_guard = check_output(parsed, [c for c, _s in ranked])
        trace.output_flag = out_guard.reason
        if self._settings.redact_answers:
            trace.answer = redact_pii(trace.answer)

        result = RAGResult(trace.answer, parsed.abstained, parsed.citations, trace)
        # 8. cache store
        self._cache.put(key, result)
        self._trace(question, result)
        return result
