"""Evaluation metrics, golden suite runner, and deterministic regression gate."""

from rag_eval_gate.evals.gate import evaluate_gate
from rag_eval_gate.evals.metrics import (
    citation_faithfulness,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from rag_eval_gate.evals.runner import evaluate_mode, run_eval_suite

__all__ = [
    "citation_faithfulness",
    "evaluate_gate",
    "evaluate_mode",
    "percentile",
    "recall_at_k",
    "reciprocal_rank",
    "run_eval_suite",
]
