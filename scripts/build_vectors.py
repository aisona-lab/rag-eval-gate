"""Generate deterministic shared-topic semantic vectors for evals/corpus_vectors.json."""

from __future__ import annotations

import json
import math
from pathlib import Path

from rag_eval_gate.data_paths import load_corpus
from rag_eval_gate.retrieval.dense import HashEmbedder, l2_normalize
from rag_eval_gate.retrieval.tokenize import tokenize

# 24 shared domain-topic axes (2-4 neighboring docs per cluster; zero per-doc 1:1 axes).
CONCEPT_DIM = 24
RESIDUAL_DIM = 48
TOTAL_DIM = CONCEPT_DIM + RESIDUAL_DIM

TOPIC_CLUSTERS: dict[int, dict[str, float]] = {
    # 0: KV-cache & GPU memory efficiency (doc_01, doc_02, doc_05)
    0: {
        "vram": 1.5,
        "hbm": 1.4,
        "hbm3": 1.3,
        "memory": 1.2,
        "graphics": 1.4,
        "card": 1.3,
        "consumption": 1.2,
        "footprint": 1.3,
        "kv": 1.3,
        "kv-cache": 1.4,
        "pagedattention": 1.2,
        "sram": 1.1,
    },
    # 1: Quantization & low-bit compression (doc_02, doc_06, doc_13, doc_22)
    1: {
        "quantization": 1.5,
        "quantizing": 1.4,
        "fp8": 1.3,
        "fp16": 1.0,
        "int4": 1.3,
        "int8": 1.3,
        "nf4": 1.2,
        "awq": 1.3,
        "gptq": 1.3,
        "qlora": 1.2,
        "lora": 1.1,
        "compressing": 1.2,
        "perplexity": 1.1,
    },
    # 2: Speculative decoding & autoregressive token generation (doc_03, doc_04, doc_39)
    2: {
        "speculative": 1.4,
        "draft": 1.4,
        "predictor": 1.4,
        "verifier": 1.4,
        "validator": 1.4,
        "autoregressive": 1.4,
        "acceptance": 1.2,
        "rejection": 1.2,
        "generation": 1.2,
        "decode": 1.2,
        "decoding": 1.2,
        "token": 0.9,
        "tokens": 0.9,
    },
    # 3: Continuous batching & attention kernels (doc_04, doc_05, doc_39)
    3: {
        "continuous": 1.4,
        "batching": 1.3,
        "iteration": 1.2,
        "prefill": 1.3,
        "chunked": 1.2,
        "flashattention": 1.4,
        "tiling": 1.3,
        "itl": 1.3,
        "ttft": 1.1,
        "streaming": 1.1,
        "sse": 1.2,
    },
    # 4: Prefix caching & prompt context reuse (doc_12, doc_14, doc_23, doc_40)
    4: {
        "prefix": 1.5,
        "radix": 1.4,
        "radixattention": 1.4,
        "precomputed": 1.5,
        "reuse": 1.4,
        "identical": 1.4,
        "instructions": 1.3,
        "attention": 1.2,
        "states": 1.2,
        "system": 0.8,
        "prompt": 1.1,
        "lost-in-the-middle": 1.3,
        "context": 0.9,
    },
    # 5: Circuit breakers & upstream outage containment (doc_08, doc_25)
    5: {
        "circuit": 1.4,
        "breaker": 1.4,
        "breakers": 1.4,
        "cascading": 1.5,
        "domino": 1.5,
        "domino-effect": 1.5,
        "outages": 1.5,
        "microservices": 1.3,
        "downstream": 1.3,
        "upstream": 1.2,
        "dependency": 1.3,
        "hangs": 1.5,
        "stalls": 1.4,
        "shedding": 1.3,
        "5xx": 1.2,
        "cooldown": 1.2,
    },
    # 6: Idempotency, retries & backoff (doc_25, doc_31, doc_50)
    6: {
        "idempotency": 1.4,
        "backoff": 1.3,
        "jitter": 1.2,
        "retries": 1.2,
        "retry": 1.2,
        "503": 1.2,
        "correlation": 1.2,
        "request-id": 1.2,
    },
    # 7: Rate limiting & token bucket throttling (doc_24, doc_47)
    7: {
        "throttling": 1.5,
        "bucket": 1.5,
        "burst": 1.5,
        "spikes": 1.5,
        "quota": 1.5,
        "steady": 1.3,
        "rate": 1.2,
        "limiting": 1.3,
        "limiter": 1.4,
        "429": 1.4,
        "retry-after": 1.3,
        "redis": 1.2,
        "lua": 1.2,
        "clients": 1.1,
    },
    # 8: Dead-letter queues & stream ingestion (doc_31, doc_44)
    8: {
        "dlq": 1.5,
        "dead-letter": 1.5,
        "poison": 1.5,
        "pill": 1.4,
        "poison-pill": 1.5,
        "unprocessable": 1.5,
        "worker": 1.3,
        "stream": 1.3,
        "blocking": 1.3,
        "kafka": 1.2,
        "sqs": 1.2,
        "ingestion": 1.2,
        "backpressure": 1.3,
        "checkpointing": 1.2,
        "maxreceivecount": 1.3,
    },
    # 9: Canary & progressive deployment rollouts (doc_15, doc_43, doc_46)
    9: {
        "canary": 1.5,
        "rollout": 1.5,
        "rollouts": 1.5,
        "progressive": 1.5,
        "gradual": 1.5,
        "rollback": 1.4,
        "reverts": 1.4,
        "promotion": 1.3,
        "revision": 1.3,
        "fraction": 1.3,
        "traffic": 1.2,
        "shifts": 1.2,
        "shift": 1.2,
        "shadow": 1.2,
        "mirroring": 1.2,
        "argo": 1.2,
    },
    # 10: GPU MIG hardware partitioning & isolation (doc_19, doc_41)
    10: {
        "mig": 1.5,
        "multi-instance": 1.4,
        "partitioning": 1.4,
        "partitions": 1.3,
        "carve": 1.5,
        "accelerator": 1.5,
        "isolated": 1.4,
        "isolation": 1.4,
        "multi-tenant": 1.4,
        "noisy-neighbor": 1.4,
        "slices": 1.4,
        "hardware": 1.3,
        "sm": 1.2,
        "dcgm": 1.2,
        "ecc": 1.2,
    },
    # 11: Multi-node distributed collectives & parallelism (doc_20, doc_21)
    11: {
        "nccl": 1.5,
        "allreduce": 1.5,
        "infiniband": 1.4,
        "rdma": 1.3,
        "nvlink": 1.4,
        "tensor": 1.3,
        "pipeline": 1.2,
        "parallelism": 1.4,
        "multi-node": 1.3,
        "topology": 1.3,
    },
    # 12: Vector search & ANN indexing (doc_09, doc_37, doc_42)
    12: {
        "pgvector": 1.5,
        "hnsw": 1.4,
        "ivf": 1.4,
        "ivf-flat": 1.4,
        "vectors": 1.3,
        "vector": 1.3,
        "embeddings": 1.2,
        "cosine": 1.3,
        "dot-product": 1.3,
        "l2": 1.3,
        "bge-small": 1.3,
        "centroids": 1.2,
    },
    # 13: Hybrid retrieval, BM25, RRF & reranking (doc_07, doc_26, doc_35, doc_36)
    13: {
        "bm25": 1.4,
        "okapi": 1.4,
        "rrf": 1.5,
        "reciprocal": 1.4,
        "fusion": 1.4,
        "hybrid": 1.4,
        "reranker": 1.4,
        "reranking": 1.4,
        "cross-encoder": 1.3,
        "bi-encoder": 1.3,
        "tie-breaking": 1.4,
        "retrieval": 1.1,
    },
    # 14: Chunking & RAG document structure (doc_14, doc_40)
    14: {
        "chunking": 1.5,
        "chunks": 1.2,
        "overlap": 1.3,
        "markdown": 1.3,
        "heading": 1.2,
        "boundaries": 1.2,
        "sandwich": 1.2,
        "reordering": 1.2,
    },
    # 15: Observability, tracing & Prometheus metrics (doc_10, doc_11, doc_50)
    15: {
        "opentelemetry": 1.5,
        "otlp": 1.4,
        "prometheus": 1.4,
        "histogram": 1.3,
        "histograms": 1.3,
        "span": 1.3,
        "spans": 1.3,
        "telemetry": 1.3,
        "observability": 1.3,
        "slo": 1.2,
        "traces": 1.2,
        "x-request-id": 1.3,
    },
    # 16: Kubernetes autoscaling, pods & cold start (doc_18, doc_30, doc_46, doc_49)
    16: {
        "kubernetes": 1.3,
        "keda": 1.4,
        "scaledobjects": 1.4,
        "autoscaling": 1.4,
        "replicas": 1.3,
        "sigterm": 1.3,
        "graceful": 1.3,
        "draining": 1.3,
        "cold-start": 1.3,
        "snapshot": 1.3,
        "snapshots": 1.3,
        "safetensors": 1.2,
        "cuda": 1.1,
    },
    # 17: Model routing, budget & semantic caching (doc_16, doc_28, doc_47)
    17: {
        "routing": 1.4,
        "router": 1.4,
        "frontier": 1.3,
        "cheap": 1.2,
        "classifier": 1.3,
        "complexity": 1.2,
        "entropy": 1.2,
        "margin": 1.2,
        "truncation": 1.2,
        "token-budget": 1.3,
        "negated": 1.2,
    },
    # 18: Evals, CI gates, faithfulness & abstention (doc_17, doc_27, doc_45, doc_48)
    18: {
        "evals": 1.4,
        "eval": 1.3,
        "gate": 1.3,
        "regression": 1.4,
        "baseline": 1.3,
        "faithfulness": 1.4,
        "citation": 1.3,
        "citations": 1.3,
        "abstention": 1.4,
        "abstain": 1.4,
        "refusal": 1.4,
        "hallucinations": 1.4,
        "holdout": 1.3,
        "contamination": 1.3,
        "mrr": 1.2,
    },
    # 19: AI security, prompt injection & PII DLP (doc_23, doc_38)
    19: {
        "injection": 1.5,
        "hijack": 1.4,
        "exfiltrate": 1.4,
        "delimiters": 1.3,
        "pii": 1.5,
        "dlp": 1.5,
        "redaction": 1.5,
        "luhn": 1.3,
        "security": 1.2,
    },
    # 20: Containers, Docker & supply-chain OIDC (doc_33, doc_34)
    20: {
        "docker": 1.4,
        "dockerfile": 1.4,
        "non-root": 1.4,
        "multi-stage": 1.4,
        "oidc": 1.4,
        "pypi": 1.3,
        "cve": 1.3,
        "unprivileged": 1.3,
    },
    # 21: FastAPI & structured FSM output (doc_29, doc_32)
    21: {
        "fastapi": 1.4,
        "uvicorn": 1.3,
        "anyio": 1.4,
        "threadpool": 1.4,
        "event-loop": 1.4,
        "fsm": 1.4,
        "grammars": 1.4,
        "constrained": 1.3,
        "pydantic": 1.2,
    },
    # 22: Fine-tuning & adapter training (doc_22, doc_30)
    22: {
        "fine-tuning": 1.4,
        "adapters": 1.4,
        "adamw": 1.3,
        "checkpoint": 1.2,
        "mmap": 1.2,
        "pickle": 1.2,
    },
    # 23: Runtime CPU/GPU hardware profiling (doc_13, doc_41, doc_49)
    23: {
        "onnx": 1.4,
        "cpu": 1.2,
        "vcpu": 1.2,
        "cordon": 1.3,
        "cordoning": 1.3,
        "dbe": 1.3,
        "xid": 1.3,
    },
}


def build_vectors(corpus_path: Path, out_path: Path) -> None:
    """Build shared-topic projection tables and precomputed chunk vectors."""
    chunks = load_corpus(corpus_path)

    term_weights: dict[str, list[float]] = {}
    for axis, term_map in TOPIC_CLUSTERS.items():
        for term, weight in term_map.items():
            vec = term_weights.setdefault(term, [0.0] * CONCEPT_DIM)
            vec[axis] += weight

    bigram_weights: dict[str, list[float]] = {}
    fallback = HashEmbedder(dim=RESIDUAL_DIM)
    chunk_vectors: dict[str, list[float]] = {}

    for chunk in chunks:
        full_text = f"{chunk.title} {chunk.text} {' '.join(chunk.tags)}"
        tokens = tokenize(full_text)
        concept_vec = [0.0] * CONCEPT_DIM

        for tok in tokens:
            w = term_weights.get(tok)
            if w is not None:
                for i, val in enumerate(w):
                    concept_vec[i] += val

        hash_vec = fallback.embed(full_text)
        residual_scale = 0.55 * math.sqrt(max(1, len(tokens)))
        combined = concept_vec + [residual_scale * x for x in hash_vec]
        normed = [round(x, 6) for x in l2_normalize(combined)]
        chunk_vectors[chunk.qualified_id] = normed

    payload = {
        "dim": TOTAL_DIM,
        "concept_dim": CONCEPT_DIM,
        "term_weights": term_weights,
        "bigram_weights": bigram_weights,
        "chunk_vectors": chunk_vectors,
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    build_vectors(root / "evals" / "corpus.jsonl", root / "evals" / "corpus_vectors.json")
    print("Generated evals/corpus_vectors.json")
