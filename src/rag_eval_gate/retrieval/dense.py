"""Dense semantic retrieval with cached latent vectors, hash fallback, and optional ONNX."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from rag_eval_gate.models import Chunk, ScoredChunk
from rag_eval_gate.retrieval.tokenize import bigrams, tokenize


def l2_normalize(vec: Sequence[float]) -> list[float]:
    """Return L2-normalized unit vector (or zero vector if norm is zero)."""
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [v / norm for v in vec]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


@runtime_checkable
class Embedder(Protocol):
    """Protocol implemented by all dense text embedders."""

    @property
    def dim(self) -> int:
        """Output vector dimensionality."""
        ...

    def embed(self, text: str) -> list[float]:
        """Embed a single text string into a unit-normalized float vector."""
        ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of text strings."""
        ...


class HashEmbedder:
    """Deterministic SHA-256 signed feature-hashing embedder for unseen queries."""

    def __init__(self, dim: int = 64) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = tokenize(text)
        features = tokens + bigrams(tokens)
        if not features:
            return vec
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = struct.unpack("<I", digest[:4])[0] % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        return l2_normalize(vec)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class CachedSemanticEmbedder:
    """Dense embedder backed by committed corpus_vectors.json + semantic projection."""

    def __init__(
        self,
        dim: int,
        concept_dim: int,
        term_weights: dict[str, list[float]],
        bigram_weights: dict[str, list[float]],
        chunk_vectors: dict[str, list[float]],
        fallback: HashEmbedder | None = None,
    ) -> None:
        self._dim = dim
        self._concept_dim = concept_dim
        self._term_weights = term_weights
        self._bigram_weights = bigram_weights
        self._chunk_vectors = chunk_vectors
        self._fallback = fallback or HashEmbedder(dim=dim - concept_dim if dim > concept_dim else dim)

    @property
    def dim(self) -> int:
        return self._dim

    @classmethod
    def from_json(cls, path: Path) -> CachedSemanticEmbedder:
        """Load semantic projection weights and precomputed corpus vectors from JSON."""
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            dim=int(data["dim"]),
            concept_dim=int(data["concept_dim"]),
            term_weights={k: [float(x) for x in v] for k, v in data["term_weights"].items()},
            bigram_weights={k: [float(x) for x in v] for k, v in data["bigram_weights"].items()},
            chunk_vectors={k: [float(x) for x in v] for k, v in data["chunk_vectors"].items()},
        )

    def get_chunk_vector(self, chunk: Chunk) -> list[float]:
        """Return precomputed chunk vector if present, otherwise embed chunk text."""
        cached = self._chunk_vectors.get(chunk.qualified_id)
        if cached is not None:
            return cached
        return self.embed(f"{chunk.title} {chunk.text} {' '.join(chunk.tags)}")

    def embed(self, text: str) -> list[float]:
        tokens = tokenize(text)
        bgs = bigrams(tokens)
        concept_vec = [0.0] * self._concept_dim

        matched_concepts = 0
        for tok in tokens:
            w = self._term_weights.get(tok)
            if w is not None:
                matched_concepts += 1
                for idx, val in enumerate(w):
                    concept_vec[idx] += val

        for bg in bgs:
            w = self._bigram_weights.get(bg)
            if w is not None:
                matched_concepts += 1
                for idx, val in enumerate(w):
                    concept_vec[idx] += 1.5 * val

        residual_dim = self._dim - self._concept_dim
        if residual_dim > 0:
            hash_vec = self._fallback.embed(text)[:residual_dim]
            # Keep semantic concept axes dominant when concepts match, hash handles OOV fallback.
            residual_weight = 0.12 if matched_concepts > 0 else 1.0
            full_vec = l2_normalize(concept_vec) + [residual_weight * x for x in hash_vec]
        else:
            full_vec = concept_vec

        return l2_normalize(full_vec)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class OnnxEmbedder:
    """Optional ONNX Runtime embedder enabled under the [ml] extra."""

    def __init__(self, session: Any, tokenizer: Any, dim: int = 384) -> None:
        self._session = session
        self._tokenizer = tokenizer
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    @classmethod
    def from_paths(cls, model_path: Path, tokenizer_path: Path, dim: int = 384) -> OnnxEmbedder:
        """Instantiate an ONNX embedder from local model and tokenizer files."""
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "OnnxEmbedder requires optional [ml] dependencies: "
                "install with `pip install 'rag-eval-gate[ml]'`"
            ) from exc

        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        return cls(session=session, tokenizer=tokenizer, dim=dim)

    def embed(self, text: str) -> list[float]:
        encoded = self._tokenizer.encode(text)
        input_ids = [encoded.ids]
        attention_mask = [encoded.attention_mask]
        outputs = self._session.run(
            None,
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )
        raw = [float(x) for x in outputs[0][0]]
        return l2_normalize(raw[: self._dim])

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class DenseIndex:
    """In-memory dense vector index with deterministic cosine ranking."""

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder) -> None:
        self._chunks = list(chunks)
        self._embedder = embedder
        self._vectors: list[list[float]] = []
        for chunk in self._chunks:
            if isinstance(embedder, CachedSemanticEmbedder):
                self._vectors.append(embedder.get_chunk_vector(chunk))
            else:
                self._vectors.append(
                    embedder.embed(f"{chunk.title} {chunk.text} {' '.join(chunk.tags)}")
                )

    @property
    def embedder_name(self) -> str:
        """Return the class name of the active embedder."""
        return type(self._embedder).__name__

    def score_all(self, query: str) -> list[tuple[float, Chunk]]:
        """Score every chunk by cosine similarity with deterministic tie-breaking."""
        q_vec = self._embedder.embed(query)
        scored = [
            (cosine_similarity(q_vec, c_vec), chunk)
            for chunk, c_vec in zip(self._chunks, self._vectors, strict=True)
        ]
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id, item[1].doc_id))
        return scored

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        """Return top-k chunks ranked by cosine similarity."""
        if top_k <= 0:
            return []
        ranked = self.score_all(query)[:top_k]
        return [
            ScoredChunk(
                chunk=chunk,
                score=round(score, 8),
                dense_score=round(score, 8),
                rank=idx + 1,
            )
            for idx, (score, chunk) in enumerate(ranked)
        ]
