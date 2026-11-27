"""Reciprocal Rank Fusion (RRF) combining lexical BM25 and dense semantic rankings."""

from __future__ import annotations

from collections.abc import Sequence

from rag_eval_gate.models import Chunk, ScoredChunk


def reciprocal_rank_fusion(
    bm25_results: Sequence[ScoredChunk],
    dense_results: Sequence[ScoredChunk],
    k: int = 60,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.25,
    top_k: int = 10,
) -> list[ScoredChunk]:
    """Fuse BM25 and Dense results via RRF with strict (-score, chunk_id, doc_id) tie-breaking."""
    if top_k <= 0:
        return []

    chunks_by_id: dict[str, Chunk] = {}
    bm25_scores: dict[str, float] = {}
    dense_scores: dict[str, float] = {}
    rrf_scores: dict[str, float] = {}

    for rank_idx, item in enumerate(bm25_results, start=1):
        qid = item.chunk.qualified_id
        chunks_by_id[qid] = item.chunk
        bm25_scores[qid] = item.bm25_score
        # Skip zero-score BM25 noise so non-matching docs do not dilute semantic candidates.
        if item.bm25_score > 0.0:
            rrf_scores[qid] = rrf_scores.get(qid, 0.0) + bm25_weight / (k + rank_idx)

    for rank_idx, item in enumerate(dense_results, start=1):
        qid = item.chunk.qualified_id
        chunks_by_id[qid] = item.chunk
        dense_scores[qid] = item.dense_score
        if item.dense_score > 0.0:
            rrf_scores[qid] = rrf_scores.get(qid, 0.0) + dense_weight / (k + rank_idx)

    fused: list[tuple[float, Chunk, str]] = [
        (rrf_scores.get(qid, 0.0), chunk, qid) for qid, chunk in chunks_by_id.items()
    ]
    fused.sort(key=lambda item: (-item[0], item[1].chunk_id, item[1].doc_id))

    results: list[ScoredChunk] = []
    for idx, (rrf_val, chunk, qid) in enumerate(fused[:top_k], start=1):
        rounded_rrf = round(rrf_val, 8)
        results.append(
            ScoredChunk(
                chunk=chunk,
                score=rounded_rrf,
                bm25_score=bm25_scores.get(qid, 0.0),
                dense_score=dense_scores.get(qid, 0.0),
                rrf_score=rounded_rrf,
                rank=idx,
            )
        )
    return results
