"""Deterministic retrieval, citation faithfulness, refusal, cost, and latency metrics."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from rag_eval_gate.models import Citation, ScoredChunk
from rag_eval_gate.retrieval.tokenize import content_tokens

_CITATION_TAG_RE = re.compile(r"\[([a-zA-Z0-9_-]+#[a-zA-Z0-9_-]+)\]")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def recall_at_k(
    retrieved_doc_ids: Sequence[str],
    expected_doc_ids: Sequence[str],
    k: int,
) -> float:
    """Compute binary recall@k for an answerable query."""
    if not expected_doc_ids:
        return 1.0
    top = set(retrieved_doc_ids[:k])
    expected = set(expected_doc_ids)
    return 1.0 if (top & expected) else 0.0


def reciprocal_rank(
    retrieved_doc_ids: Sequence[str],
    expected_doc_ids: Sequence[str],
) -> float:
    """Compute Reciprocal Rank for an answerable query."""
    if not expected_doc_ids:
        return 1.0
    expected = set(expected_doc_ids)
    for idx, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected:
            return 1.0 / idx
    return 0.0


def citation_faithfulness(
    answer: str,
    citations: Sequence[Citation],
    retrieved_chunks: Sequence[ScoredChunk],
    should_abstain: bool,
    abstained: bool,
) -> float:
    """Deterministic faithfulness via [doc_id#chunk_id] validity and token/numeric overlap."""
    if should_abstain:
        return 1.0 if abstained else 0.0
    if abstained:
        return 0.0

    by_qid = {c.chunk.qualified_id: c.chunk for c in retrieved_chunks}
    found_tags = _CITATION_TAG_RE.findall(answer)
    if not found_tags or not citations:
        return 0.0

    valid_tags = [tag for tag in found_tags if tag in by_qid]
    tag_validity = len(valid_tags) / len(found_tags)
    if not valid_tags:
        return 0.0

    clean_answer = _CITATION_TAG_RE.sub("", answer)
    answer_tokens = set(content_tokens(clean_answer))
    answer_nums = set(_NUMBER_RE.findall(clean_answer))

    cited_text = " ".join(
        f"{by_qid[tag].title} {by_qid[tag].text}" for tag in set(valid_tags)
    )
    cited_tokens = set(content_tokens(cited_text))
    cited_nums = set(_NUMBER_RE.findall(cited_text))

    token_overlap = (
        len(answer_tokens & cited_tokens) / len(answer_tokens)
        if answer_tokens
        else 0.0
    )
    numeric_overlap = (
        len(answer_nums & cited_nums) / len(answer_nums)
        if answer_nums
        else 1.0
    )

    score = 0.25 * tag_validity + 0.50 * token_overlap + 0.25 * numeric_overlap
    return round(min(1.0, max(0.0, score)), 6)


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute deterministic linear-interpolated percentile over a sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(ordered[lo], 4)
    frac = rank - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 4)
