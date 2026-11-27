"""Unit tests for <15 ms confidence/cost router, extractive client, and OpenAI retries/fallback."""

from __future__ import annotations

import json

import httpx

from rag_eval_gate.data_paths import load_golden_evals, resolve_evals_dir
from rag_eval_gate.evals.metrics import percentile
from rag_eval_gate.models import Chunk, QueryRequest, RouteTier, ScoredChunk
from rag_eval_gate.pipeline import RAGPipeline
from rag_eval_gate.routing import (
    ConfidenceCostRouter,
    DeterministicExtractiveClient,
    OpenAICompatibleClient,
)


def test_router_latency_under_5ms_p95_and_cost_savings() -> None:
    edir = resolve_evals_dir()
    pipeline = RAGPipeline.from_evals_dir(edir)
    cases = load_golden_evals(edir / "golden.jsonl")

    router_latencies: list[float] = []
    tiers: list[RouteTier] = []
    for _ in range(5):
        for case in cases:
            chunks, _, _, _ = pipeline.retrieve(
                case.query,
                mode=QueryRequest(query=case.query).mode,
                top_k=5,
            )
            decision = pipeline.router.route(case.query, chunks, budget_usd=0.05)
            router_latencies.append(decision.latency_ms)
            tiers.append(decision.tier)

    p95 = percentile(router_latencies, 95.0)
    assert p95 < 5.0, f"Router p95 latency too high: {p95} ms"
    assert RouteTier.CHEAP in tiers
    assert RouteTier.FRONTIER in tiers
    assert RouteTier.ABSTAIN in tiers


def test_router_budget_cap_downgrade_and_exhaustion() -> None:
    router = ConfidenceCostRouter()
    chunk = Chunk(
        doc_id="doc_06",
        chunk_id="c06",
        title="AWQ and GPTQ Quantization",
        text="Compare AWQ and GPTQ quantization tradeoffs with FP8 KV-cache savings.",
    )
    cand = ScoredChunk(
        chunk=chunk,
        score=0.82,
        dense_score=0.82,
        rerank_score=0.82,
        rank=1,
    )
    complex_q = "Compare AWQ and GPTQ quantization tradeoffs and explain how they combine."

    frontier_dec = router.route(complex_q, [cand], budget_usd=0.05)
    assert frontier_dec.tier == RouteTier.FRONTIER

    cheap_dec = router.route(complex_q, [cand], budget_usd=0.0002)
    assert cheap_dec.tier == RouteTier.CHEAP
    assert cheap_dec.reason == "budget_cap_downgrade_to_cheap"

    abstain_dec = router.route(complex_q, [cand], budget_usd=0.0)
    assert abstain_dec.tier == RouteTier.ABSTAIN
    assert abstain_dec.reason == "budget_cap_exhausted"


def test_extractive_client_emits_citations_and_refusal() -> None:
    router = ConfidenceCostRouter()
    client = DeterministicExtractiveClient()
    chunk = Chunk(
        doc_id="doc_01",
        chunk_id="c01",
        title="PagedAttention",
        text="PagedAttention uses 16-token blocks and cuts fragmentation below 4%.",
    )
    cand = ScoredChunk(chunk=chunk, score=0.9, dense_score=0.85, rerank_score=0.9, rank=1)

    cheap_route = router.route("What block size does PagedAttention use?", [cand])
    res = client.generate("What block size does PagedAttention use?", [cand], cheap_route, "r1")
    assert not res.abstained
    assert "[doc_01#c01]" in res.answer
    assert res.citations[0].qualified_id == "doc_01#c01"

    abstain_route = router.route("SAP payroll connector port?", [], budget_usd=0.05)
    refusal = client.generate("SAP payroll connector port?", [], abstain_route, "r2")
    assert refusal.abstained
    assert refusal.citations == []
    assert refusal.estimated_cost_usd == 0.0


def test_openai_client_retries_idempotency_and_fallback() -> None:
    router = ConfidenceCostRouter()
    chunk = Chunk(
        doc_id="doc_06",
        chunk_id="c06",
        title="AWQ and GPTQ",
        text="AWQ protects top 1% salient channels and reduces VRAM by 3.6x.",
    )
    cand = ScoredChunk(chunk=chunk, score=0.85, dense_score=0.85, rerank_score=0.85, rank=1)
    q = "Compare AWQ and GPTQ quantization tradeoffs and explain VRAM savings."
    route = router.route(q, [cand], budget_usd=0.05)

    # 1. Transient 429 + 503 followed by 200 with Idempotency-Key verification.
    seen_headers: list[dict[str, str]] = []
    attempts = {"count": 0}

    def retry_transport(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        seen_headers.append(dict(request.headers))
        if attempts["count"] == 1:
            return httpx.Response(429, json={"error": "rate_limit"})
        if attempts["count"] == 2:
            return httpx.Response(503, json={"error": "unavailable"})
        body = {
            "choices": [{"message": {"content": "AWQ reduces VRAM by 3.6x [doc_06#c06]."}}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 12},
        }
        return httpx.Response(200, json=body)

    client = OpenAICompatibleClient(
        base_url="https://mock.local/v1",
        api_key="test-key",
        max_retries=2,
        base_backoff_s=0.001,
        client=httpx.Client(transport=httpx.MockTransport(retry_transport)),
    )
    ok = client.generate(q, [cand], route, request_id="req-abc")
    assert attempts["count"] == 3
    assert not ok.fallback_used
    assert ok.citations[0].qualified_id == "doc_06#c06"
    assert all(h["idempotency-key"] == f"req-abc:{route.tier.value}" for h in seen_headers)
    assert all(h["x-request-id"] == "req-abc" for h in seen_headers)

    # 2. Frontier timeout -> downgrade to cheap model succeeds.
    called_models: list[str] = []

    def timeout_frontier_transport(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        called_models.append(payload["model"])
        if payload["model"] == "gpt-4o":
            raise httpx.ReadTimeout("simulated timeout", request=request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "AWQ reduces VRAM by 3.6x [doc_06#c06]."}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 10},
            },
        )

    downgrade_client = OpenAICompatibleClient(
        base_url="https://mock.local/v1",
        api_key="test-key",
        max_retries=1,
        base_backoff_s=0.001,
        client=httpx.Client(transport=httpx.MockTransport(timeout_frontier_transport)),
    )
    downgraded = downgrade_client.generate(q, [cand], route, request_id="req-deg")
    assert downgraded.fallback_used
    assert downgraded.model_name == "gpt-4o-mini"
    assert "downgraded_from_frontier" in (downgraded.fallback_reason or "")
    assert "gpt-4o" in called_models and "gpt-4o-mini" in called_models

    # 3. Total upstream failure -> automatic fallback to DeterministicExtractiveClient.
    def always_fail_transport(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "down"})

    fail_client = OpenAICompatibleClient(
        base_url="https://mock.local/v1",
        api_key="test-key",
        max_retries=1,
        base_backoff_s=0.001,
        client=httpx.Client(transport=httpx.MockTransport(always_fail_transport)),
    )
    extractive = fail_client.generate(q, [cand], route, request_id="req-ext")
    assert extractive.fallback_used
    assert "extractive_fallback" in (extractive.fallback_reason or "")
    assert "[doc_06#c06]" in extractive.answer
