"""Path resolution and loading helpers for corpus, vectors, golden evals, and baseline."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any

from rag_eval_gate.models import Chunk, EvalCase
from rag_eval_gate.retrieval.dense import CachedSemanticEmbedder


def resolve_evals_dir(evals_dir: Path | None = None) -> Path:
    """Resolve the directory holding corpus.jsonl, corpus_vectors.json, golden.jsonl, and baseline.json."""
    if evals_dir is not None:
        return evals_dir

    cwd_evals = Path.cwd() / "evals"
    if (cwd_evals / "corpus.jsonl").is_file():
        return cwd_evals

    repo_evals = Path(__file__).resolve().parent.parent.parent / "evals"
    if (repo_evals / "corpus.jsonl").is_file():
        return repo_evals

    pkg_evals = Path(str(resources.files("rag_eval_gate").joinpath("evals_data")))
    if (pkg_evals / "corpus.jsonl").is_file():
        return pkg_evals

    raise FileNotFoundError(
        "Could not locate evals directory containing corpus.jsonl"
    )


def load_corpus(path: Path) -> list[Chunk]:
    """Load corpus chunks from a JSONL file."""
    chunks: list[Chunk] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        chunks.append(Chunk.model_validate_json(stripped))
    return chunks


def load_golden_evals(path: Path) -> list[EvalCase]:
    """Load golden evaluation cases from a JSONL file."""
    cases: list[EvalCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        cases.append(EvalCase.model_validate_json(stripped))
    return cases


def load_embedder(path: Path) -> CachedSemanticEmbedder:
    """Load the committed CachedSemanticEmbedder from corpus_vectors.json."""
    return CachedSemanticEmbedder.from_json(path)


def load_baseline(path: Path) -> dict[str, Any]:
    """Load committed baseline metrics JSON."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data
