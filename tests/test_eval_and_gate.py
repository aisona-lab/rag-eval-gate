"""Tests for golden evaluation suite, ablation improvements, faithfulness, and CI gate."""

from __future__ import annotations

import pytest

from rag_eval_gate.cli import main as cli_main
from rag_eval_gate.data_paths import load_baseline, load_golden_evals, resolve_evals_dir
from rag_eval_gate.evals import citation_faithfulness, evaluate_gate, evaluate_mode
from rag_eval_gate.models import Chunk, Citation, RetrievalMode, ScoredChunk
from rag_eval_gate.pipeline import RAGPipeline


def test_hybrid_rerank_beats_bm25_and_dense_baselines() -> None:
    edir = resolve_evals_dir()
    pipeline = RAGPipeline.from_evals_dir(edir)
    cases = load_golden_evals(edir / "golden.jsonl")

    bm25_metrics, _ = evaluate_mode(pipeline, cases, mode=RetrievalMode.BM25)
    dense_metrics, _ = evaluate_mode(pipeline, cases, mode=RetrievalMode.DENSE)
    hybrid_metrics, _ = evaluate_mode(pipeline, cases, mode=RetrievalMode.HYBRID_RERANK)

    assert hybrid_metrics.recall_at_1 > bm25_metrics.recall_at_1 + 0.15
    assert hybrid_metrics.recall_at_5 > bm25_metrics.recall_at_5 + 0.15
    assert hybrid_metrics.mrr > bm25_metrics.mrr + 0.15
    assert hybrid_metrics.recall_at_1 > dense_metrics.recall_at_1
    assert hybrid_metrics.mrr > dense_metrics.mrr
    assert hybrid_metrics.citation_faithfulness >= 0.95
    assert hybrid_metrics.refusal_accuracy >= 0.95
    assert hybrid_metrics.cost_savings_pct >= 65.0


def test_citation_faithfulness_checks_tags_and_numbers() -> None:
    chunk = Chunk(
        doc_id="doc_01",
        chunk_id="c01",
        title="PagedAttention",
        text="PagedAttention uses 16-token blocks and lowers fragmentation below 4%.",
    )
    retrieved = [ScoredChunk(chunk=chunk, score=0.9, rank=1)]
    valid_cite = [
        Citation(
            doc_id="doc_01",
            chunk_id="c01",
            qualified_id="doc_01#c01",
            quote=chunk.text,
        )
    ]

    good = citation_faithfulness(
        answer="PagedAttention uses 16-token blocks and lowers fragmentation below 4% [doc_01#c01].",
        citations=valid_cite,
        retrieved_chunks=retrieved,
        should_abstain=False,
        abstained=False,
    )
    bad_num = citation_faithfulness(
        answer="PagedAttention uses 999-token blocks [doc_01#c01].",
        citations=valid_cite,
        retrieved_chunks=retrieved,
        should_abstain=False,
        abstained=False,
    )
    bad_tag = citation_faithfulness(
        answer="PagedAttention uses 16-token blocks [unknown#c99].",
        citations=valid_cite,
        retrieved_chunks=retrieved,
        should_abstain=False,
        abstained=False,
    )
    assert good > 0.9
    assert bad_num < good
    assert bad_tag == 0.0


def test_eval_gate_passes_baseline_and_ignores_cpu_jitter() -> None:
    edir = resolve_evals_dir()
    pipeline = RAGPipeline.from_evals_dir(edir)
    cases = load_golden_evals(edir / "golden.jsonl")
    baseline = load_baseline(edir / "baseline.json")

    metrics, _ = evaluate_mode(pipeline, cases, mode=RetrievalMode.HYBRID_RERANK)
    assert evaluate_gate(metrics, baseline).passed is True

    # Simulate extreme CPU latency jitter; gate must remain passing.
    jittered = metrics.model_copy(
        update={"p50_ms": 950.0, "p95_ms": 2500.0, "router_p95_ms": 14.0}
    )
    assert evaluate_gate(jittered, baseline).passed is True


def test_eval_gate_fails_on_deterministic_regression() -> None:
    edir = resolve_evals_dir()
    pipeline = RAGPipeline.from_evals_dir(edir)
    cases = load_golden_evals(edir / "golden.jsonl")
    baseline = load_baseline(edir / "baseline.json")

    metrics, _ = evaluate_mode(pipeline, cases, mode=RetrievalMode.HYBRID_RERANK)
    regressed_recall = metrics.model_copy(update={"recall_at_1": 0.70})
    gate_res = evaluate_gate(regressed_recall, baseline)
    assert gate_res.passed is False
    assert any(c.metric == "recall_at_1" and not c.passed for c in gate_res.checks)

    regressed_cost = metrics.model_copy(update={"simulated_cost_per_1k_usd": 2.25})
    assert evaluate_gate(regressed_cost, baseline).passed is False


def test_cli_gate_exits_nonzero_on_bm25_regression(capsys: pytest.CaptureFixture[str]) -> None:
    rc_pass = cli_main(["gate", "--mode", "hybrid_rerank"])
    assert rc_pass == 0
    out_pass = capsys.readouterr().out
    assert "RAG Eval Gate: PASS" in out_pass

    rc_fail = cli_main(["gate", "--mode", "bm25"])
    assert rc_fail == 1
    out_fail = capsys.readouterr().out
    assert "RAG Eval Gate: FAIL" in out_fail
