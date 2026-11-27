"""Grounded answer generators: offline deterministic extractive + OpenAI-compatible client."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import httpx

from rag_eval_gate.models import Citation, GenerationResult, RouteDecision, RouteTier, ScoredChunk
from rag_eval_gate.retrieval.tokenize import content_tokens
from rag_eval_gate.routing.router import estimate_tier_cost_usd, estimate_tokens

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

REFUSAL_MESSAGE = (
    "I cannot answer this reliably from the indexed knowledge base because "
    "no retrieved passage provides sufficient supporting evidence."
)


@runtime_checkable
class LLMClient(Protocol):
    """Protocol implemented by grounded response generators."""

    def generate(
        self,
        query: str,
        chunks: Sequence[ScoredChunk],
        route: RouteDecision,
        request_id: str,
    ) -> GenerationResult:
        """Produce a grounded answer with [doc_id#chunk_id] citations or explicit refusal."""
        ...


def _best_sentences(query: str, text: str, max_sentences: int = 2) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    if not sentences:
        return [text.strip()] if text.strip() else []
    q_tokens = set(content_tokens(query))
    scored: list[tuple[float, int, str]] = []
    for idx, sent in enumerate(sentences):
        s_tokens = set(content_tokens(sent))
        overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
        scored.append((overlap, -idx, sent))
    scored.sort(reverse=True)
    picked = [sent for _, _, sent in scored[:max_sentences]]
    # Preserve original sentence order for readability.
    order = {s: i for i, s in enumerate(sentences)}
    picked.sort(key=lambda s: order[s])
    return picked


class DeterministicExtractiveClient:
    """Zero-key deterministic grounded responder emitting [doc_id#chunk_id] citations."""

    def generate(
        self,
        query: str,
        chunks: Sequence[ScoredChunk],
        route: RouteDecision,
        request_id: str,
    ) -> GenerationResult:
        _ = request_id
        if route.tier == RouteTier.ABSTAIN or not chunks:
            return GenerationResult(
                answer=REFUSAL_MESSAGE,
                citations=[],
                abstained=True,
                model_name="deterministic-extractive",
                tokens_in=estimate_tokens(query),
                tokens_out=estimate_tokens(REFUSAL_MESSAGE),
                estimated_cost_usd=0.0,
            )

        max_chunks = 3 if route.tier == RouteTier.FRONTIER else 1
        selected: list[ScoredChunk] = [chunks[0]]
        if max_chunks > 1:
            top_score = max(chunks[0].score, 1e-6)
            for cand in chunks[1:max_chunks]:
                if cand.score >= 0.35 * top_score or cand.dense_score >= 0.30:
                    selected.append(cand)

        citations: list[Citation] = []
        answer_parts: list[str] = []
        context_tokens_in = estimate_tokens(query) + 48

        for idx, item in enumerate(selected):
            chunk = item.chunk
            context_tokens_in += estimate_tokens(chunk.text)
            sents = _best_sentences(
                query,
                chunk.text,
                max_sentences=2 if idx == 0 else 1,
            )
            excerpt = " ".join(sents)
            tag = f"[{chunk.qualified_id}]"
            answer_parts.append(f"{excerpt} {tag}")
            citations.append(
                Citation(
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    qualified_id=chunk.qualified_id,
                    quote=excerpt,
                )
            )

        answer = " ".join(answer_parts)
        tokens_out = estimate_tokens(answer)
        sim_cost = estimate_tier_cost_usd(route.tier, context_tokens_in, tokens_out)

        return GenerationResult(
            answer=answer,
            citations=citations,
            abstained=False,
            model_name=f"deterministic-extractive-{route.tier.value}",
            tokens_in=context_tokens_in,
            tokens_out=tokens_out,
            estimated_cost_usd=sim_cost,
        )


class OpenAICompatibleClient:
    """HTTP OpenAI-compatible client with timeout, bounded retries, idempotency, and fallback."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        cheap_model: str = "gpt-4o-mini",
        frontier_model: str = "gpt-4o",
        timeout_s: float = 8.0,
        max_retries: int = 2,
        base_backoff_s: float = 0.25,
        client: httpx.Client | None = None,
        fallback_client: DeterministicExtractiveClient | None = None,
    ) -> None:
        self._base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self._api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self._cheap_model = cheap_model
        self._frontier_model = frontier_model
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._base_backoff_s = base_backoff_s
        self._client = client
        self._fallback = fallback_client or DeterministicExtractiveClient()

    def _post_with_retries(
        self,
        model: str,
        prompt: str,
        request_id: str,
        tier: RouteTier,
    ) -> tuple[str, int, int]:
        payload = {
            "model": model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Answer concisely using ONLY the provided context chunks. "
                        "Cite every factual claim using [doc_id#chunk_id]."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Idempotency-Key": f"{request_id}:{tier.value}",
            "X-Request-ID": request_id,
        }

        owns_client = self._client is None
        http_client = self._client or httpx.Client(timeout=self._timeout_s)
        try:
            last_error: Exception | None = None
            for attempt in range(self._max_retries + 1):
                try:
                    resp = http_client.post(
                        f"{self._base_url}/chat/completions",
                        json=payload,
                        headers=headers,
                        timeout=self._timeout_s,
                    )
                    if resp.status_code == 429 or resp.status_code >= 500:
                        last_error = httpx.HTTPStatusError(
                            f"Transient status {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                        if attempt < self._max_retries:
                            time.sleep(self._base_backoff_s * (2**attempt))
                            continue
                        raise last_error
                    resp.raise_for_status()
                    data = resp.json()
                    content = str(data["choices"][0]["message"]["content"]).strip()
                    usage = data.get("usage", {})
                    tokens_in = int(usage.get("prompt_tokens", estimate_tokens(prompt)))
                    tokens_out = int(usage.get("completion_tokens", estimate_tokens(content)))
                    return content, tokens_in, tokens_out
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_error = exc
                    if attempt < self._max_retries:
                        time.sleep(self._base_backoff_s * (2**attempt))
                        continue
                    raise
            if last_error is not None:
                raise last_error
            raise RuntimeError("Unexpected retry exit")
        finally:
            if owns_client:
                http_client.close()

    def _extract_citations(
        self, answer: str, chunks: Sequence[ScoredChunk]
    ) -> list[Citation]:
        by_qid = {c.chunk.qualified_id: c.chunk for c in chunks}
        found_qids = re.findall(r"\[([a-zA-Z0-9_-]+#[a-zA-Z0-9_-]+)\]", answer)
        citations: list[Citation] = []
        seen: set[str] = set()
        for qid in found_qids:
            if qid in seen or qid not in by_qid:
                continue
            seen.add(qid)
            chunk = by_qid[qid]
            citations.append(
                Citation(
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    qualified_id=chunk.qualified_id,
                    quote=chunk.text[:220],
                )
            )
        return citations

    def generate(
        self,
        query: str,
        chunks: Sequence[ScoredChunk],
        route: RouteDecision,
        request_id: str,
    ) -> GenerationResult:
        if route.tier == RouteTier.ABSTAIN or not chunks:
            return self._fallback.generate(query, chunks, route, request_id)

        if not self._api_key:
            res = self._fallback.generate(query, chunks, route, request_id)
            return res.model_copy(
                update={
                    "fallback_used": True,
                    "fallback_reason": "missing_api_key",
                }
            )

        context_lines = [
            f"[{c.chunk.qualified_id}] ({c.chunk.title}): {c.chunk.text}"
            for c in chunks[:3]
        ]
        prompt = f"Context:\n{chr(10).join(context_lines)}\n\nQuestion: {query}"

        tiers_to_try: list[RouteTier] = (
            [RouteTier.FRONTIER, RouteTier.CHEAP]
            if route.tier == RouteTier.FRONTIER
            else [RouteTier.CHEAP]
        )

        last_reason = "upstream_error"
        for idx, try_tier in enumerate(tiers_to_try):
            model = self._frontier_model if try_tier == RouteTier.FRONTIER else self._cheap_model
            est_in = estimate_tokens(prompt)
            est_out = 120 if try_tier == RouteTier.FRONTIER else 70
            if estimate_tier_cost_usd(try_tier, est_in, est_out) > route.budget_usd:
                last_reason = "budget_cap_exceeded"
                continue
            try:
                content, tokens_in, tokens_out = self._post_with_retries(
                    model=model,
                    prompt=prompt,
                    request_id=request_id,
                    tier=try_tier,
                )
                citations = self._extract_citations(content, chunks)
                cost = estimate_tier_cost_usd(try_tier, tokens_in, tokens_out)
                return GenerationResult(
                    answer=content,
                    citations=citations,
                    abstained=False,
                    model_name=model,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    estimated_cost_usd=cost,
                    fallback_used=idx > 0,
                    fallback_reason=f"downgraded_from_frontier:{last_reason}" if idx > 0 else None,
                )
            except (httpx.HTTPError, httpx.TimeoutException, KeyError, ValueError) as exc:
                last_reason = type(exc).__name__

        fallback_res = self._fallback.generate(query, chunks, route, request_id)
        return fallback_res.model_copy(
            update={
                "fallback_used": True,
                "fallback_reason": f"extractive_fallback:{last_reason}",
            }
        )
