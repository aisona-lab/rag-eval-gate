"""End-to-end deterministic Hybrid RAG + confidence/cost routing pipeline."""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from pathlib import Path

from rag_eval_gate.data_paths import load_corpus, load_embedder, resolve_evals_dir
from rag_eval_gate.models import (
    Chunk,
    QueryRequest,
    QueryResponse,
    RequestTrace,
    RetrievalMode,
    ScoredChunk,
)
from rag_eval_gate.retrieval import (
    BM25Index,
    DenseIndex,
    DeterministicReranker,
    Embedder,
    reciprocal_rank_fusion,
)
from rag_eval_gate.routing import (
    ConfidenceCostRouter,
    DeterministicExtractiveClient,
    LLMClient,
    OpenAICompatibleClient,
)
from rag_eval_gate.telemetry import MetricsRegistry, emit_structured_log


class RAGPipeline:
    """Orchestrates retrieval, reranking, local routing, grounded generation, and telemetry."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder,
        router: ConfidenceCostRouter | None = None,
        offline_client: LLMClient | None = None,
        live_client: LLMClient | None = None,
        metrics_registry: MetricsRegistry | None = None,
        emit_logs: bool = False,
    ) -> None:
        self.chunks = list(chunks)
        self.bm25 = BM25Index(self.chunks)
        self.dense = DenseIndex(self.chunks, embedder)
        self.reranker = DeterministicReranker()
        self.router = router or ConfidenceCostRouter()
        self.offline_client = offline_client or DeterministicExtractiveClient()
        self.live_client = live_client or OpenAICompatibleClient()
        self.metrics_registry = metrics_registry or MetricsRegistry()
        self._emit_logs = emit_logs

    @classmethod
    def from_evals_dir(
        cls,
        evals_dir: Path | None = None,
        emit_logs: bool = False,
    ) -> RAGPipeline:
        """Instantiate pipeline from corpus.jsonl and corpus_vectors.json."""
        resolved = resolve_evals_dir(evals_dir)
        chunks = load_corpus(resolved / "corpus.jsonl")
        embedder = load_embedder(resolved / "corpus_vectors.json")
        return cls(chunks=chunks, embedder=embedder, emit_logs=emit_logs)

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode,
        top_k: int,
    ) -> tuple[list[ScoredChunk], float, float, float]:
        """Execute selected retrieval mode and return (chunks, bm25_ms, dense_ms, rerank_ms)."""
        bm25_ms = 0.0
        dense_ms = 0.0
        rerank_ms = 0.0

        if mode == RetrievalMode.BM25:
            t0 = time.perf_counter_ns()
            results = self.bm25.search(query, top_k=top_k)
            bm25_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            return results, bm25_ms, dense_ms, rerank_ms

        if mode == RetrievalMode.DENSE:
            t0 = time.perf_counter_ns()
            results = self.dense.search(query, top_k=top_k)
            dense_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            return results, bm25_ms, dense_ms, rerank_ms

        cand_k = max(top_k * 3, 15)
        t_b0 = time.perf_counter_ns()
        bm25_hits = self.bm25.search(query, top_k=cand_k)
        bm25_ms = (time.perf_counter_ns() - t_b0) / 1_000_000.0

        t_d0 = time.perf_counter_ns()
        dense_hits = self.dense.search(query, top_k=cand_k)
        dense_ms = (time.perf_counter_ns() - t_d0) / 1_000_000.0

        if mode == RetrievalMode.HYBRID:
            fused = reciprocal_rank_fusion(bm25_hits, dense_hits, top_k=top_k)
            return fused, bm25_ms, dense_ms, rerank_ms

        t_r0 = time.perf_counter_ns()
        fused_pool = reciprocal_rank_fusion(
            bm25_hits,
            dense_hits,
            top_k=max(top_k * 2, 10),
        )
        reranked = self.reranker.rerank(
            query=query,
            candidates=fused_pool,
            bm25_index=self.bm25,
            top_k=top_k,
        )
        rerank_ms = (time.perf_counter_ns() - t_r0) / 1_000_000.0
        return reranked, bm25_ms, dense_ms, rerank_ms

    def query(
        self,
        request: QueryRequest,
        request_id: str | None = None,
    ) -> QueryResponse:
        """Run full RAG pipeline for a QueryRequest."""
        req_id = request_id or uuid.uuid4().hex[:12]
        t_start = time.perf_counter_ns()

        chunks, bm25_ms, dense_ms, rerank_ms = self.retrieve(
            query=request.query,
            mode=request.mode,
            top_k=request.top_k,
        )

        route = self.router.route(
            query=request.query,
            chunks=chunks,
            budget_usd=request.budget_usd,
        )

        client = self.live_client if request.use_live_llm else self.offline_client
        t_llm0 = time.perf_counter_ns()
        gen = client.generate(
            query=request.query,
            chunks=chunks,
            route=route,
            request_id=req_id,
        )
        llm_ms = (time.perf_counter_ns() - t_llm0) / 1_000_000.0
        total_ms = (time.perf_counter_ns() - t_start) / 1_000_000.0

        trace = RequestTrace(
            request_id=req_id,
            bm25_ms=round(bm25_ms, 4),
            dense_ms=round(dense_ms, 4),
            rerank_ms=round(rerank_ms, 4),
            router_ms=round(route.latency_ms, 4),
            llm_ms=round(llm_ms, 4),
            total_ms=round(total_ms, 4),
            route_tier=route.tier,
            tokens_in=gen.tokens_in,
            tokens_out=gen.tokens_out,
            estimated_cost_usd=gen.estimated_cost_usd,
            citations=[c.qualified_id for c in gen.citations],
            abstained=gen.abstained,
            fallback_used=gen.fallback_used,
        )
        self.metrics_registry.record(trace)
        if self._emit_logs:
            emit_structured_log(trace)

        return QueryResponse(
            request_id=req_id,
            query=request.query,
            mode=request.mode,
            answer=gen.answer,
            citations=gen.citations,
            abstained=gen.abstained,
            route=route,
            chunks=chunks,
            trace=trace,
        )
