"""Deterministic Okapi BM25 retriever with strict tie-breaking."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from rag_eval_gate.models import Chunk, ScoredChunk
from rag_eval_gate.retrieval.tokenize import STOPWORDS, tokenize


def _bm25_tokens(text: str) -> list[str]:
    return [tok for tok in tokenize(text) if tok not in STOPWORDS]


class BM25Index:
    """In-memory Okapi BM25 index over document chunks."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self._chunks: list[Chunk] = list(chunks)
        self._k1 = k1
        self._b = b
        self._num_docs = len(self._chunks)
        self._doc_freqs: Counter[str] = Counter()
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []

        for chunk in self._chunks:
            full_text = f"{chunk.title} {chunk.text} {' '.join(chunk.tags)}"
            tokens = _bm25_tokens(full_text)
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                self._doc_freqs[term] += 1

        self._avgdl = (
            sum(self._doc_lengths) / self._num_docs if self._num_docs > 0 else 1.0
        ) or 1.0

        self._idf: dict[str, float] = {
            term: math.log((self._num_docs - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in self._doc_freqs.items()
        }

    def idf(self, term: str) -> float:
        """Return IDF weight for a term (defaults to max unseen IDF)."""
        if term in self._idf:
            return self._idf[term]
        return math.log((self._num_docs + 0.5) / 0.5 + 1.0) if self._num_docs > 0 else 1.0

    def score_all(self, query: str) -> list[tuple[float, Chunk]]:
        """Score every indexed chunk deterministically for the given query."""
        q_tokens = _bm25_tokens(query)
        if not q_tokens or self._num_docs == 0:
            return [(0.0, chunk) for chunk in self._chunks]

        scored: list[tuple[float, Chunk]] = []
        for idx, chunk in enumerate(self._chunks):
            tf_map = self._doc_term_freqs[idx]
            dl = self._doc_lengths[idx]
            norm_len = 1.0 - self._b + self._b * (dl / self._avgdl)
            score = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self._k1 * norm_len
                score += idf * (tf * (self._k1 + 1.0)) / denom
            scored.append((score, chunk))

        scored.sort(key=lambda item: (-item[0], item[1].chunk_id, item[1].doc_id))
        return scored

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        """Return top-k chunks ranked by BM25 with strict (-score, chunk_id) tie-breaking."""
        if top_k <= 0:
            return []
        ranked = self.score_all(query)[:top_k]
        return [
            ScoredChunk(
                chunk=chunk,
                score=round(score, 8),
                bm25_score=round(score, 8),
                rank=idx + 1,
            )
            for idx, (score, chunk) in enumerate(ranked)
        ]
