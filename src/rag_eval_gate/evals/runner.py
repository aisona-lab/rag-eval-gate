"""Evaluation runner executing golden cases and optional retrieval-mode ablations."""

from __future__ import annotations

from collections.abc import Sequence

from rag_eval_gate.evals.metrics import (
    citation_faithfulness,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from rag_eval_gate.models import (
    EvalCase,
    EvalCaseResult,
    EvalMetrics,
    EvalReport,
    QueryRequest,
    RetrievalMode,
    RouteTier,
)
from rag_eval_gate.pipeline import RAGPipeline
from rag_eval_gate.routing.router import estimate_tier_cost_usd


def evaluate_mode(
    pipeline: RAGPipeline,
    cases: Sequence[EvalCase],
    mode: RetrievalMode,
    top_k: int = 5,
    budget_usd: float = 0.05,
) -> tuple[EvalMetrics, list[EvalCaseResult]]:
    """Evaluate all golden cases under a single retrieval mode."""
    case_results: list[EvalCaseResult] = []
    answerable_r1: list[float] = []
    answerable_r5: list[float] = []
    answerable_rr: list[float] = []
    faithfulness_scores: list[float] = []
    refusal_scores: list[float] = []
    tier_matches: list[float] = []
    sim_costs: list[float] = []
    frontier_costs: list[float] = []
    total_latencies: list[float] = []
    router_latencies: list[float] = []

    for case in cases:
        resp = pipeline.query(
            QueryRequest(
                query=case.query,
                mode=mode,
                top_k=top_k,
                budget_usd=budget_usd,
                use_live_llm=False,
            ),
            request_id=f"eval-{case.eval_id}",
        )
        retrieved_docs = [c.chunk.doc_id for c in resp.chunks]
        r1 = recall_at_k(retrieved_docs, case.expected_doc_ids, 1)
        r5 = recall_at_k(retrieved_docs, case.expected_doc_ids, 5)
        rr = reciprocal_rank(retrieved_docs, case.expected_doc_ids)

        faith = citation_faithfulness(
            answer=resp.answer,
            citations=resp.citations,
            retrieved_chunks=resp.chunks,
            should_abstain=case.should_abstain,
            abstained=resp.abstained,
        )
        refusal_ok = 1.0 if (resp.abstained == case.should_abstain) else 0.0
        tier_ok = 1.0 if (resp.route.tier == case.expected_tier) else 0.0

        always_frontier = estimate_tier_cost_usd(
            RouteTier.FRONTIER,
            resp.trace.tokens_in,
            max(resp.trace.tokens_out, 110),
        )

        if not case.should_abstain:
            answerable_r1.append(r1)
            answerable_r5.append(r5)
            answerable_rr.append(rr)

        faithfulness_scores.append(faith)
        refusal_scores.append(refusal_ok)
        tier_matches.append(tier_ok)
        sim_costs.append(resp.trace.estimated_cost_usd)
        frontier_costs.append(always_frontier)
        total_latencies.append(resp.trace.total_ms)
        router_latencies.append(resp.trace.router_ms)

        case_results.append(
            EvalCaseResult(
                eval_id=case.eval_id,
                category=case.category,
                retrieved_doc_ids=retrieved_docs,
                recall_at_1=round(r1, 4),
                recall_at_5=round(r5, 4),
                reciprocal_rank=round(rr, 4),
                citation_faithfulness=round(faith, 4),
                refusal_correct=refusal_ok,
                predicted_tier=resp.route.tier,
                expected_tier=case.expected_tier,
                abstained=resp.abstained,
                simulated_cost_usd=resp.trace.estimated_cost_usd,
                always_frontier_cost_usd=always_frontier,
                router_ms=resp.trace.router_ms,
                total_ms=resp.trace.total_ms,
            )
        )

    n = max(1, len(cases))
    n_ans = max(1, len(answerable_r1))
    cost_1k = (sum(sim_costs) / n) * 1000.0
    frontier_1k = (sum(frontier_costs) / n) * 1000.0
    savings_pct = ((frontier_1k - cost_1k) / frontier_1k * 100.0) if frontier_1k > 0.0 else 0.0

    metrics = EvalMetrics(
        mode=mode,
        num_cases=len(cases),
        recall_at_1=round(sum(answerable_r1) / n_ans, 4),
        recall_at_5=round(sum(answerable_r5) / n_ans, 4),
        mrr=round(sum(answerable_rr) / n_ans, 4),
        citation_faithfulness=round(sum(faithfulness_scores) / n, 4),
        refusal_accuracy=round(sum(refusal_scores) / n, 4),
        router_tier_accuracy=round(sum(tier_matches) / n, 4),
        simulated_cost_per_1k_usd=round(cost_1k, 4),
        always_frontier_cost_per_1k_usd=round(frontier_1k, 4),
        cost_savings_pct=round(savings_pct, 2),
        p50_ms=percentile(total_latencies, 50.0),
        p95_ms=percentile(total_latencies, 95.0),
        router_p50_ms=percentile(router_latencies, 50.0),
        router_p95_ms=percentile(router_latencies, 95.0),
    )
    return metrics, case_results


def run_eval_suite(
    pipeline: RAGPipeline,
    cases: Sequence[EvalCase],
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
    include_ablations: bool = False,
    include_cases: bool = False,
) -> EvalReport:
    """Run the golden evaluation suite with optional mode ablations."""
    primary_metrics, primary_cases = evaluate_mode(pipeline, cases, mode=mode)
    ablations: list[EvalMetrics] = []
    if include_ablations:
        for ab_mode in (
            RetrievalMode.BM25,
            RetrievalMode.DENSE,
            RetrievalMode.HYBRID,
            RetrievalMode.HYBRID_RERANK,
        ):
            if ab_mode == mode:
                ablations.append(primary_metrics)
            else:
                ab_metrics, _ = evaluate_mode(pipeline, cases, mode=ab_mode)
                ablations.append(ab_metrics)

    return EvalReport(
        metrics=primary_metrics,
        ablations=ablations,
        cases=primary_cases if include_cases else [],
    )
