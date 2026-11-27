"""Retrieval components: BM25, Dense semantic embeddings, RRF fusion, and Reranker."""

from rag_eval_gate.retrieval.bm25 import BM25Index
from rag_eval_gate.retrieval.dense import (
    CachedSemanticEmbedder,
    DenseIndex,
    Embedder,
    HashEmbedder,
    OnnxEmbedder,
    cosine_similarity,
)
from rag_eval_gate.retrieval.hybrid import reciprocal_rank_fusion
from rag_eval_gate.retrieval.rerank import DeterministicReranker

__all__ = [
    "BM25Index",
    "CachedSemanticEmbedder",
    "DenseIndex",
    "DeterministicReranker",
    "Embedder",
    "HashEmbedder",
    "OnnxEmbedder",
    "cosine_similarity",
    "reciprocal_rank_fusion",
]
