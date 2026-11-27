"""Unit tests for BM25, Dense semantic retrieval, RRF hybrid fusion, and Reranker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from rag_eval_gate.data_paths import load_corpus, load_embedder, resolve_evals_dir
from rag_eval_gate.models import Chunk
from rag_eval_gate.retrieval import (
    BM25Index,
    DenseIndex,
    DeterministicReranker,
    HashEmbedder,
    OnnxEmbedder,
    cosine_similarity,
    reciprocal_rank_fusion,
)


def test_bm25_strict_tie_breaking() -> None:
    chunks = [
        Chunk(doc_id="doc_b", chunk_id="c02", title="Alpha", text="alpha beta gamma"),
        Chunk(doc_id="doc_a", chunk_id="c01", title="Alpha", text="alpha beta gamma"),
        Chunk(doc_id="doc_c", chunk_id="c01", title="Alpha", text="alpha beta gamma"),
    ]
    bm25 = BM25Index(chunks)
    hits = bm25.search("alpha beta", top_k=3)
    assert [(h.chunk.chunk_id, h.chunk.doc_id) for h in hits] == [
        ("c01", "doc_a"),
        ("c01", "doc_c"),
        ("c02", "doc_b"),
    ]
    assert hits[0].bm25_score == hits[1].bm25_score == hits[2].bm25_score


def test_cached_semantic_embedder_solves_paraphrase_where_bm25_misses() -> None:
    edir = resolve_evals_dir()
    chunks = load_corpus(edir / "corpus.jsonl")
    embedder = load_embedder(edir / "corpus_vectors.json")

    bm25 = BM25Index(chunks)
    dense = DenseIndex(chunks, embedder)

    paraphrase = (
        "How can I cut graphics card memory consumption during long sequence LLM inference?"
    )
    bm25_top = bm25.search(paraphrase, top_k=5)
    dense_top = dense.search(paraphrase, top_k=5)

    assert "doc_02" in [h.chunk.doc_id for h in dense_top[:2]]
    assert dense_top[0].dense_score > 0.40
    assert "doc_02" not in [h.chunk.doc_id for h in bm25_top]

    paraphrase_2 = (
        "How do we stop domino-effect outages across microservices when a downstream dependency hangs?"
    )
    bm25_top_2 = bm25.search(paraphrase_2, top_k=5)
    dense_top_2 = dense.search(paraphrase_2, top_k=5)
    assert dense_top_2[0].chunk.doc_id == "doc_08"
    assert dense_top_2[0].dense_score > 0.40
    assert "doc_08" not in [h.chunk.doc_id for h in bm25_top_2]


def test_hash_embedder_deterministic_unit_vector() -> None:
    emb = HashEmbedder(dim=64)
    v1 = emb.embed("unseen oov query xyz123")
    v2 = emb.embed("unseen oov query xyz123")
    assert v1 == v2
    assert len(v1) == 64
    assert pytest.approx(cosine_similarity(v1, v2), abs=1e-6) == 1.0


def test_onnx_embedder_with_stub_session_and_missing_extra(tmp_path: Path) -> None:
    class _Encoded:
        def __init__(self) -> None:
            self.ids = [101, 202]
            self.attention_mask = [1, 1]

    class _StubTokenizer:
        def encode(self, _text: str) -> _Encoded:
            return _Encoded()

    class _StubSession:
        def run(self, _outputs: Any, inputs: dict[str, Any]) -> list[list[list[float]]]:
            assert "input_ids" in inputs
            return [[[3.0, 4.0, 0.0, 0.0]]]

    emb = OnnxEmbedder(session=_StubSession(), tokenizer=_StubTokenizer(), dim=4)
    vec = emb.embed("hello onnx")
    assert len(vec) == 4
    assert pytest.approx(vec[0], abs=1e-6) == 0.6
    assert pytest.approx(vec[1], abs=1e-6) == 0.8

    with pytest.raises(RuntimeError, match=r"rag-eval-gate\[ml\]"):
        OnnxEmbedder.from_paths(tmp_path / "model.onnx", tmp_path / "tok.json")


def test_rrf_and_reranker_deterministic_ordering() -> None:
    chunks = [
        Chunk(doc_id="d2", chunk_id="c02", title="RRF", text="reciprocal rank fusion"),
        Chunk(doc_id="d1", chunk_id="c01", title="RRF", text="reciprocal rank fusion"),
    ]
    bm25 = BM25Index(chunks)
    dense = DenseIndex(chunks, HashEmbedder(dim=32))
    b_hits = bm25.search("reciprocal rank fusion", top_k=2)
    d_hits = dense.search("reciprocal rank fusion", top_k=2)
    fused = reciprocal_rank_fusion(b_hits, d_hits, top_k=2)
    reranked = DeterministicReranker().rerank("reciprocal rank fusion", fused, bm25, top_k=2)

    assert len(reranked) == 2
    assert reranked[0].chunk.chunk_id == "c01"
    assert reranked[0].rank == 1
    assert reranked[1].rank == 2
