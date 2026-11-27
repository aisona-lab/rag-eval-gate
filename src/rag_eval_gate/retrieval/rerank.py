"""Deterministic cross-signal reranker over fused hybrid candidates."""

from __future__ import annotations

from collections.abc import Sequence

from rag_eval_gate.models import ScoredChunk
from rag_eval_gate.retrieval.bm25 import BM25Index
from rag_eval_gate.retrieval.tokenize import bigrams, content_tokens


class DeterministicReranker:
    """Cross-signal reranker combining RRF, dense similarity, IDF lexical coverage, and bigrams."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredChunk],
        bm25_index: BM25Index | None = None,
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        """Rerank candidates deterministically with (-score, chunk_id, doc_id) tie-breaking."""
        if not candidates or top_k <= 0:
            return []

        q_tokens = content_tokens(query)
        q_bigrams = set(bigrams(q_tokens))
        max_rrf = max((c.rrf_score for c in candidates), default=0.0) or 1.0

        if bm25_index is not None and q_tokens:
            token_weights = {tok: bm25_index.idf(tok) for tok in set(q_tokens)}
        else:
            token_weights = dict.fromkeys(set(q_tokens), 1.0)
        total_q_weight = sum(token_weights.values()) or 1.0

        rescored: list[tuple[float, ScoredChunk]] = []
        for cand in candidates:
            norm_rrf = cand.rrf_score / max_rrf if max_rrf > 0.0 else 0.0
            dense_signal = max(0.0, cand.dense_score)

            doc_tokens = set(content_tokens(f"{cand.chunk.text} {' '.join(cand.chunk.tags)}"))
            title_tokens = set(content_tokens(cand.chunk.title))
            doc_bigrams = set(bigrams(content_tokens(f"{cand.chunk.title} {cand.chunk.text}")))

            matched_weight = sum(
                w for tok, w in token_weights.items() if tok in doc_tokens or tok in title_tokens
            )
            exact_coverage = matched_weight / total_q_weight if q_tokens else 0.0
            title_overlap = (
                sum(1.0 for tok in set(q_tokens) if tok in title_tokens) / len(set(q_tokens))
                if q_tokens
                else 0.0
            )
            phrase_bonus = (
                len(q_bigrams & doc_bigrams) / len(q_bigrams) if q_bigrams else 0.0
            )

            rerank_score = (
                0.42 * norm_rrf
                + 0.30 * dense_signal
                + 0.16 * exact_coverage
                + 0.07 * title_overlap
                + 0.05 * phrase_bonus
            )
            rescored.append((rerank_score, cand))

        rescored.sort(
            key=lambda item: (-item[0], item[1].chunk.chunk_id, item[1].chunk.doc_id)
        )

        output: list[ScoredChunk] = []
        for idx, (score_val, cand) in enumerate(rescored[:top_k], start=1):
            rounded = round(score_val, 8)
            output.append(
                cand.model_copy(
                    update={
                        "score": rounded,
                        "rerank_score": rounded,
                        "rank": idx,
                    }
                )
            )
        return output
