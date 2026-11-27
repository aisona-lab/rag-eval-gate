"""Core typed schemas for retrieval, routing, generation, telemetry, and eval gating."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class RetrievalMode(StrEnum):
    """Supported retrieval pipeline modes."""

    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class RouteTier(StrEnum):
    """Target execution tier selected by the confidence/cost router."""

    CHEAP = "cheap"
    FRONTIER = "frontier"
    ABSTAIN = "abstain"


class EvalCategory(StrEnum):
    """Golden evaluation query categories."""

    LEXICAL = "lexical"
    SEMANTIC = "semantic"
    COMPLEX_FRONTIER = "complex_frontier"
    UNANSWERABLE = "unanswerable"


class Chunk(BaseModel):
    """A single indexed document chunk."""

    doc_id: str
    chunk_id: str
    title: str
    text: str
    tags: list[str] = Field(default_factory=list)

    @property
    def qualified_id(self) -> str:
        """Canonical doc#chunk identifier used in citations and tie-breaking."""
        return f"{self.doc_id}#{self.chunk_id}"


class ScoredChunk(BaseModel):
    """Retrieved chunk with component and fused scores."""

    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    rank: int = 1


class RouterFeatures(BaseModel):
    """Numeric feature vector consumed by the <15 ms router."""

    query_token_count_norm: float
    multi_clause_signal: float
    analytical_complexity: float
    top1_score: float
    top1_top2_margin: float
    score_entropy: float
    max_dense_sim: float
    lexical_overlap_top1: float


class RouteDecision(BaseModel):
    """Routing decision with probability, confidence, budget, and timing."""

    tier: RouteTier
    reason: str
    complexity_prob: float
    confidence_score: float
    estimated_cost_usd: float
    budget_usd: float
    features: RouterFeatures
    latency_ms: float
    backend: str = "linear"


class Citation(BaseModel):
    """Grounded citation pointing to an indexed chunk."""

    doc_id: str
    chunk_id: str
    qualified_id: str
    quote: str


class GenerationResult(BaseModel):
    """Output produced by an LLMClient implementation."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool
    model_name: str
    tokens_in: int
    tokens_out: int
    estimated_cost_usd: float
    fallback_used: bool = False
    fallback_reason: str | None = None


class RequestTrace(BaseModel):
    """Structured per-request telemetry record."""

    request_id: str
    bm25_ms: float
    dense_ms: float
    rerank_ms: float
    router_ms: float
    llm_ms: float
    total_ms: float
    route_tier: RouteTier
    tokens_in: int
    tokens_out: int
    estimated_cost_usd: float
    citations: list[str]
    abstained: bool
    fallback_used: bool = False


class QueryRequest(BaseModel):
    """API request payload for POST /v1/query."""

    query: str = Field(..., min_length=1, max_length=2000)
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    top_k: int = Field(default=5, ge=1, le=20)
    budget_usd: float = Field(default=0.05, ge=0.0, le=10.0)
    use_live_llm: bool = False


class QueryResponse(BaseModel):
    """API response payload for POST /v1/query."""

    request_id: str
    query: str
    mode: RetrievalMode
    answer: str
    citations: list[Citation]
    abstained: bool
    route: RouteDecision
    chunks: list[ScoredChunk]
    trace: RequestTrace


class EvalCase(BaseModel):
    """Single golden evaluation case."""

    eval_id: str
    query: str
    category: EvalCategory
    expected_doc_ids: list[str]
    expected_tier: RouteTier
    should_abstain: bool = False
    required_facts: list[str] = Field(default_factory=list)


class EvalCaseResult(BaseModel):
    """Measured outcome on a single golden evaluation case."""

    eval_id: str
    category: EvalCategory
    retrieved_doc_ids: list[str]
    recall_at_1: float
    recall_at_5: float
    reciprocal_rank: float
    citation_faithfulness: float
    refusal_correct: float
    predicted_tier: RouteTier
    expected_tier: RouteTier
    abstained: bool
    simulated_cost_usd: float
    always_frontier_cost_usd: float
    router_ms: float
    total_ms: float


class EvalMetrics(BaseModel):
    """Aggregated evaluation metrics for a single pipeline configuration."""

    mode: RetrievalMode
    num_cases: int
    recall_at_1: float
    recall_at_5: float
    mrr: float
    citation_faithfulness: float
    refusal_accuracy: float
    router_tier_accuracy: float
    simulated_cost_per_1k_usd: float
    always_frontier_cost_per_1k_usd: float
    cost_savings_pct: float
    p50_ms: float
    p95_ms: float
    router_p50_ms: float
    router_p95_ms: float


class EvalRunRequest(BaseModel):
    """API request payload for POST /v1/eval/run."""

    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    include_ablations: bool = False
    include_cases: bool = False


class EvalReport(BaseModel):
    """Full evaluation report with optional mode ablations and case breakdown."""

    metrics: EvalMetrics
    ablations: list[EvalMetrics] = Field(default_factory=list)
    cases: list[EvalCaseResult] = Field(default_factory=list)


class GateCheck(BaseModel):
    """Result of comparing one deterministic metric against baseline.json."""

    metric: str
    baseline: float
    current: float
    min_allowed: float | None = None
    max_allowed: float | None = None
    passed: bool


class GateResult(BaseModel):
    """Result of running the deterministic regression gate."""

    passed: bool
    checks: list[GateCheck]
    current_metrics: EvalMetrics
    advisory_latency: dict[str, float]
