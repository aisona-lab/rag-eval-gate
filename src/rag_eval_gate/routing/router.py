"""Lightweight <15 ms confidence + complexity router with optional ONNX support."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rag_eval_gate.models import RouteDecision, RouterFeatures, RouteTier, ScoredChunk
from rag_eval_gate.retrieval.tokenize import content_tokens, tokenize

CHEAP_INPUT_USD_PER_1M = 0.15
CHEAP_OUTPUT_USD_PER_1M = 0.60
FRONTIER_INPUT_USD_PER_1M = 5.00
FRONTIER_OUTPUT_USD_PER_1M = 15.00

_CLAUSE_MARKERS: frozenset[str] = frozenset(
    {"and", "vs", "versus", "compare", "between", "whereas", "plus"}
)
_ANALYTICAL_MARKERS: frozenset[str] = frozenset(
    {
        "architecture",
        "compare",
        "comparison",
        "combine",
        "combined",
        "debug",
        "design",
        "diagnose",
        "difference",
        "differences",
        "evaluate",
        "explain",
        "failure",
        "interact",
        "interaction",
        "mitigate",
        "optimize",
        "tradeoff",
        "tradeoffs",
        "why",
    }
)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token-count estimator (~1.3x whitespace words)."""
    words = len(text.split())
    return max(1, math.ceil(words * 1.3))


def estimate_tier_cost_usd(tier: RouteTier, tokens_in: int, tokens_out: int) -> float:
    """Estimate USD cost for a request at a given tier."""
    if tier == RouteTier.ABSTAIN:
        return 0.0
    if tier == RouteTier.CHEAP:
        cost = (
            tokens_in * CHEAP_INPUT_USD_PER_1M + tokens_out * CHEAP_OUTPUT_USD_PER_1M
        ) / 1_000_000.0
        return round(cost, 8)
    cost = (
        tokens_in * FRONTIER_INPUT_USD_PER_1M + tokens_out * FRONTIER_OUTPUT_USD_PER_1M
    ) / 1_000_000.0
    return round(cost, 8)


def _normalize_candidate_score(cand: ScoredChunk) -> float:
    if cand.rerank_score > 0.0:
        return min(1.0, max(0.0, cand.rerank_score))
    if cand.dense_score > 0.0:
        return min(1.0, max(0.0, cand.dense_score))
    if cand.rrf_score > 0.0:
        return min(1.0, max(0.0, cand.rrf_score * 30.0))
    if cand.bm25_score > 0.0:
        return min(1.0, cand.bm25_score / 12.0)
    return 0.0


def _shannon_entropy(scores: Sequence[float]) -> float:
    if len(scores) <= 1:
        return 0.0
    scaled = [s * 5.0 for s in scores]
    max_s = max(scaled)
    exps = [math.exp(s - max_s) for s in scaled]
    total = sum(exps) or 1.0
    probs = [e / total for e in exps]
    entropy = -sum(p * math.log(p) for p in probs if p > 1e-12)
    max_entropy = math.log(len(scores))
    return min(1.0, max(0.0, entropy / max_entropy)) if max_entropy > 0.0 else 0.0


def extract_router_features(query: str, chunks: Sequence[ScoredChunk]) -> RouterFeatures:
    """Extract numeric complexity and retrieval-confidence features in <1 ms."""
    q_tokens = tokenize(query)
    q_content = content_tokens(query)
    q_set = set(q_tokens)
    q_content_set = set(q_content)

    token_count_norm = min(1.0, len(q_tokens) / 22.0)

    clause_hits = sum(1 for tok in q_tokens if tok in _CLAUSE_MARKERS)
    punct_clauses = query.count(",") + query.count(";") + max(0, query.count("?") - 1)
    multi_clause_signal = min(1.0, (clause_hits + punct_clauses) / 2.0)

    analytical_hits = sum(1 for tok in q_set if tok in _ANALYTICAL_MARKERS)
    analytical_complexity = min(1.0, analytical_hits / 2.0)

    norm_scores = [_normalize_candidate_score(c) for c in chunks[:5]]
    top1_score = norm_scores[0] if norm_scores else 0.0
    top2_score = norm_scores[1] if len(norm_scores) > 1 else 0.0
    top1_top2_margin = max(0.0, top1_score - top2_score)
    score_entropy = _shannon_entropy(norm_scores)
    max_dense_sim = max((max(0.0, c.dense_score) for c in chunks[:5]), default=0.0)

    if chunks and q_content_set:
        top_chunk = chunks[0].chunk
        doc_tokens = set(
            content_tokens(f"{top_chunk.title} {top_chunk.text} {' '.join(top_chunk.tags)}")
        )
        lexical_overlap_top1 = len(q_content_set & doc_tokens) / len(q_content_set)
    else:
        lexical_overlap_top1 = 0.0

    return RouterFeatures(
        query_token_count_norm=round(token_count_norm, 6),
        multi_clause_signal=round(multi_clause_signal, 6),
        analytical_complexity=round(analytical_complexity, 6),
        top1_score=round(top1_score, 6),
        top1_top2_margin=round(top1_top2_margin, 6),
        score_entropy=round(score_entropy, 6),
        max_dense_sim=round(max_dense_sim, 6),
        lexical_overlap_top1=round(lexical_overlap_top1, 6),
    )


class ConfidenceCostRouter:
    """Fast local logistic/ONNX classifier routing queries to cheap, frontier, or abstain."""

    # Calibrated logistic weights over RouterFeatures (8 features).
    _WEIGHTS: tuple[float, ...] = (
        1.60,   # query_token_count_norm
        2.10,   # multi_clause_signal
        2.40,   # analytical_complexity
        -0.55,  # top1_score
        -1.60,  # top1_top2_margin
        0.95,   # score_entropy
        0.10,   # max_dense_sim
        -0.45,  # lexical_overlap_top1
    )
    _BIAS: float = -2.15

    def __init__(
        self,
        frontier_threshold: float = 0.62,
        abstain_evidence_threshold: float = 0.30,
        min_dense_sim: float = 0.25,
        onnx_session: Any | None = None,
    ) -> None:
        self._frontier_threshold = frontier_threshold
        self._abstain_evidence_threshold = abstain_evidence_threshold
        self._min_dense_sim = min_dense_sim
        self._onnx_session = onnx_session

    @classmethod
    def with_onnx(
        cls,
        model_path: Path,
        frontier_threshold: float = 0.62,
        abstain_evidence_threshold: float = 0.30,
        min_dense_sim: float = 0.25,
    ) -> ConfidenceCostRouter:
        """Load an optional ONNX classifier session under [ml]."""
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "ONNX router requires optional [ml] dependencies: "
                "install with `pip install 'rag-eval-gate[ml]'`"
            ) from exc

        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        return cls(
            frontier_threshold=frontier_threshold,
            abstain_evidence_threshold=abstain_evidence_threshold,
            min_dense_sim=min_dense_sim,
            onnx_session=session,
        )

    def _complexity_probability(self, features: RouterFeatures) -> tuple[float, str]:
        vec = [
            features.query_token_count_norm,
            features.multi_clause_signal,
            features.analytical_complexity,
            features.top1_score,
            features.top1_top2_margin,
            features.score_entropy,
            features.max_dense_sim,
            features.lexical_overlap_top1,
        ]
        if self._onnx_session is not None:
            input_name = self._onnx_session.get_inputs()[0].name
            outputs = self._onnx_session.run(None, {input_name: [vec]})
            prob = float(outputs[0][0][0])
            return max(0.0, min(1.0, prob)), "onnx"

        logit = self._BIAS + sum(w * x for w, x in zip(self._WEIGHTS, vec, strict=True))
        prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
        return prob, "linear"

    def route(
        self,
        query: str,
        chunks: Sequence[ScoredChunk],
        budget_usd: float = 0.05,
    ) -> RouteDecision:
        """Select cheap, frontier, or abstain based on confidence, complexity, and budget."""
        start_ns = time.perf_counter_ns()
        features = extract_router_features(query, chunks)

        top1_dense = max(0.0, chunks[0].dense_score) if chunks else 0.0
        evidence_score = (
            0.50 * max(top1_dense, features.max_dense_sim * 0.5)
            + 0.30 * features.top1_score
            + 0.20 * features.lexical_overlap_top1
        )
        complexity_prob, backend = self._complexity_probability(features)

        context_text = " ".join(c.chunk.text for c in chunks[:3])
        est_tokens_in = estimate_tokens(query) + estimate_tokens(context_text) + 48
        est_tokens_out_cheap = 70
        est_tokens_out_frontier = 140

        cheap_cost = estimate_tier_cost_usd(RouteTier.CHEAP, est_tokens_in, est_tokens_out_cheap)
        frontier_cost = estimate_tier_cost_usd(
            RouteTier.FRONTIER, est_tokens_in, est_tokens_out_frontier
        )

        # 1. Abstention check: low semantic + lexical evidence.
        if (
            not chunks
            or evidence_score < self._abstain_evidence_threshold
            or (
                top1_dense < self._min_dense_sim
                and features.max_dense_sim < self._min_dense_sim
                and features.lexical_overlap_top1 < 0.35
            )
            or (top1_dense < 0.22 and features.lexical_overlap_top1 < 0.25)
        ):
            tier = RouteTier.ABSTAIN
            reason = "low_retrieval_confidence"
            est_cost = 0.0
        elif complexity_prob >= self._frontier_threshold:
            if frontier_cost <= budget_usd:
                tier = RouteTier.FRONTIER
                reason = "complex_synthesis_frontier"
                est_cost = frontier_cost
            elif cheap_cost <= budget_usd:
                tier = RouteTier.CHEAP
                reason = "budget_cap_downgrade_to_cheap"
                est_cost = cheap_cost
            else:
                tier = RouteTier.ABSTAIN
                reason = "budget_cap_exhausted"
                est_cost = 0.0
        else:
            if cheap_cost <= budget_usd:
                tier = RouteTier.CHEAP
                reason = "high_confidence_direct_cheap"
                est_cost = cheap_cost
            else:
                tier = RouteTier.ABSTAIN
                reason = "budget_cap_exhausted"
                est_cost = 0.0

        latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 4)
        return RouteDecision(
            tier=tier,
            reason=reason,
            complexity_prob=round(complexity_prob, 6),
            confidence_score=round(evidence_score, 6),
            estimated_cost_usd=est_cost,
            budget_usd=budget_usd,
            features=features,
            latency_ms=latency_ms,
            backend=backend,
        )
