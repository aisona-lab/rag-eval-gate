"""Generate deterministic semantic concept vectors for evals/corpus_vectors.json."""

from __future__ import annotations

import json
import math
from pathlib import Path

from rag_eval_gate.data_paths import load_corpus
from rag_eval_gate.retrieval.dense import HashEmbedder, l2_normalize
from rag_eval_gate.retrieval.tokenize import bigrams, tokenize

CONCEPT_DIM = 50
RESIDUAL_DIM = 16
TOTAL_DIM = CONCEPT_DIM + RESIDUAL_DIM

# Each entry maps a semantic concept axis index -> (unigrams, bigrams) with semantic weights.
CONCEPT_CLUSTERS: dict[int, tuple[dict[str, float], dict[str, float]]] = {
    0: (
        {
            "vram": 1.6,
            "hbm": 1.5,
            "hbm3": 1.5,
            "gpu": 1.1,
            "graphics": 1.4,
            "card": 1.3,
            "memory": 1.3,
            "consumption": 1.3,
            "footprint": 1.4,
            "activation": 0.9,
            "activations": 0.9,
        },
        {
            "graphics card": 1.8,
            "memory consumption": 1.7,
            "memory footprint": 1.7,
            "vram footprint": 1.7,
            "long sequence": 1.4,
            "long contexts": 1.4,
            "long-context": 1.4,
        },
    ),
    1: (
        {
            "kv": 1.4,
            "kv-cache": 1.5,
            "pagedattention": 1.4,
            "vllm": 1.1,
            "attention": 1.0,
            "states": 1.1,
            "block": 0.9,
            "blocks": 0.9,
            "fragmentation": 1.1,
        },
        {"kv cache": 1.6, "attention states": 1.6},
    ),
    2: (
        {
            "quantization": 1.6,
            "quantizing": 1.5,
            "fp8": 1.5,
            "fp16": 1.1,
            "e4m3": 1.3,
            "int4": 1.4,
            "awq": 1.5,
            "gptq": 1.5,
            "compressing": 1.2,
            "perplexity": 1.0,
        },
        {"weight quantization": 1.5, "kv-cache fp8": 1.6},
    ),
    3: (
        {
            "speculative": 1.7,
            "draft": 1.5,
            "predictor": 1.5,
            "verifier": 1.5,
            "validator": 1.5,
            "acceptance": 1.2,
            "rejection": 1.2,
            "autoregressive": 1.2,
            "gamma": 1.2,
            "tokens": 0.6,
            "generation": 0.8,
        },
        {
            "draft model": 1.7,
            "fast predictor": 1.7,
            "target verifier": 1.7,
            "large validator": 1.7,
            "token generation": 1.5,
        },
    ),
    4: (
        {
            "continuous": 1.5,
            "iteration": 1.3,
            "batching": 1.3,
            "prefill": 1.4,
            "chunked": 1.3,
            "itl": 1.4,
            "inter-token": 1.4,
        },
        {"continuous batching": 1.7, "chunked prefill": 1.6, "inter-token latency": 1.6},
    ),
    5: (
        {
            "flashattention": 1.7,
            "flashattention-2": 1.7,
            "sram": 1.5,
            "tiling": 1.5,
            "io-aware": 1.6,
            "dot-product": 1.2,
            "kernel": 1.2,
        },
        {"scaled dot-product": 1.6},
    ),
    6: (
        {
            "rrf": 1.7,
            "reciprocal": 1.6,
            "rank": 1.2,
            "fusion": 1.6,
            "hybrid": 1.4,
            "merges": 1.1,
            "ordinal": 1.3,
            "smoothing": 1.2,
        },
        {"reciprocal rank": 1.7, "rank fusion": 1.7, "hybrid retrieval": 1.6},
    ),
    7: (
        {
            "circuit": 1.5,
            "breaker": 1.5,
            "breakers": 1.5,
            "cascading": 1.6,
            "domino": 1.6,
            "domino-effect": 1.7,
            "microservices": 1.4,
            "outages": 1.5,
            "hangs": 1.5,
            "stalls": 1.5,
            "downstream": 1.3,
            "upstream": 1.2,
            "dependency": 1.3,
            "shedding": 1.4,
            "cooldown": 1.2,
            "half-open": 1.4,
        },
        {
            "circuit breaker": 1.7,
            "cascading failure": 1.8,
            "domino-effect outages": 1.8,
            "downstream dependency": 1.7,
            "load shedding": 1.6,
        },
    ),
    8: (
        {
            "pgvector": 1.7,
            "hnsw": 1.6,
            "ivf": 1.6,
            "ivf-flat": 1.6,
            "ef_construction": 1.5,
            "centroids": 1.4,
            "vacuum": 1.3,
            "reindex": 1.3,
        },
        {"ivf flat": 1.6},
    ),
    9: (
        {
            "opentelemetry": 1.7,
            "otlp": 1.6,
            "spans": 1.4,
            "span": 1.4,
            "observability": 1.3,
            "sampling": 1.2,
            "traces": 1.2,
        },
        {"head-based sampling": 1.5, "tail sampling": 1.5},
    ),
    10: (
        {
            "prometheus": 1.7,
            "histogram": 1.5,
            "histograms": 1.5,
            "histogram_quantile": 1.6,
            "buckets": 1.3,
            "slo": 1.3,
            "alerts": 1.1,
        },
        {"histogram buckets": 1.6},
    ),
    11: (
        {
            "prefix": 1.6,
            "radix": 1.6,
            "radixattention": 1.7,
            "reuse": 1.4,
            "precomputed": 1.5,
            "identical": 1.4,
            "shared": 1.2,
            "instructions": 1.3,
            "system": 0.9,
            "prompt": 1.0,
            "ttft": 1.1,
        },
        {
            "prefix caching": 1.8,
            "radix tree": 1.7,
            "precomputed attention": 1.7,
            "identical instructions": 1.6,
            "system prompt": 1.5,
        },
    ),
    12: (
        {
            "onnx": 1.7,
            "int8": 1.5,
            "cpu": 1.3,
            "classifier": 1.3,
            "intra_op_num_threads": 1.5,
            "ort_enable_all": 1.5,
        },
        {"onnx runtime": 1.7, "dynamic quantization": 1.6},
    ),
    13: (
        {
            "chunking": 1.7,
            "chunks": 1.2,
            "overlap": 1.4,
            "markdown": 1.4,
            "heading": 1.3,
            "boundaries": 1.3,
            "sever": 1.2,
        },
        {"semantic chunking": 1.6, "token overlap": 1.5},
    ),
    14: (
        {
            "canary": 1.7,
            "rollouts": 1.5,
            "rollout": 1.5,
            "argo": 1.5,
            "progressive": 1.4,
            "fraction": 1.5,
            "exposes": 1.4,
            "promotion": 1.4,
            "rollback": 1.4,
            "slice": 1.1,
            "traffic": 1.1,
            "users": 1.0,
            "version": 1.1,
        },
        {
            "canary rollouts": 1.8,
            "small fraction": 1.7,
            "live users": 1.6,
            "full promotion": 1.6,
            "traffic shift": 1.6,
        },
    ),
    15: (
        {
            "router": 1.6,
            "routing": 1.5,
            "logistic": 1.4,
            "entropy": 1.4,
            "margin": 1.3,
            "frontier": 1.4,
            "cheap": 1.3,
            "spend": 1.2,
        },
        {"model routing": 1.6, "cost reduction": 1.5},
    ),
    16: (
        {
            "abstain": 1.7,
            "abstention": 1.7,
            "refusal": 1.6,
            "hallucination": 1.6,
            "hallucinations": 1.6,
            "fabricate": 1.5,
            "parametric": 1.4,
            "out-of-domain": 1.4,
        },
        {"hallucination control": 1.7, "refusal gates": 1.6},
    ),
    17: (
        {
            "keda": 1.7,
            "scaledobjects": 1.6,
            "autoscaling": 1.6,
            "kubernetes": 1.2,
            "queue": 1.4,
            "queues": 1.4,
            "queued": 1.4,
            "hpa": 1.5,
            "replicas": 1.4,
        },
        {"queue depth": 1.6},
    ),
    18: (
        {
            "mig": 1.7,
            "multi-instance": 1.6,
            "partitioning": 1.5,
            "partitions": 1.4,
            "carve": 1.6,
            "accelerator": 1.6,
            "isolated": 1.5,
            "isolation": 1.5,
            "multi-tenant": 1.6,
            "noisy-neighbor": 1.5,
            "slices": 1.4,
            "compute": 1.1,
        },
        {
            "hardware isolation": 1.7,
            "compute slices": 1.7,
            "physical accelerator": 1.7,
            "multi-tenant": 1.5,
        },
    ),
    19: (
        {
            "nccl": 1.7,
            "allreduce": 1.7,
            "infiniband": 1.6,
            "rdma": 1.5,
            "nvls": 1.5,
            "topology": 1.4,
            "ring": 1.3,
            "tree": 1.3,
        },
        {"nccl allreduce": 1.7},
    ),
    20: (
        {
            "parallelism": 1.6,
            "tensor": 1.4,
            "pipeline": 1.4,
            "nvlink": 1.5,
            "bubble": 1.4,
            "multi-node": 1.4,
        },
        {"tensor parallelism": 1.7, "pipeline parallelism": 1.7},
    ),
    21: (
        {
            "qlora": 1.7,
            "nf4": 1.6,
            "lora": 1.6,
            "fine-tuning": 1.6,
            "adapters": 1.5,
            "adamw": 1.4,
        },
        {"fine tuning": 1.6},
    ),
    22: (
        {
            "injection": 1.7,
            "hijack": 1.5,
            "exfiltrate": 1.5,
            "delimiters": 1.4,
            "malicious": 1.4,
            "attacks": 1.3,
        },
        {"prompt injection": 1.8},
    ),
    23: (
        {
            "bucket": 1.6,
            "throttling": 1.7,
            "rate": 1.2,
            "limiting": 1.3,
            "limiter": 1.5,
            "burst": 1.6,
            "spikes": 1.6,
            "quota": 1.6,
            "steady": 1.4,
            "429": 1.5,
            "retry-after": 1.4,
            "redis": 1.2,
            "lua": 1.3,
        },
        {
            "token bucket": 1.8,
            "rate limiting": 1.7,
            "throttling algorithm": 1.7,
            "brief spikes": 1.6,
            "request quota": 1.6,
        },
    ),
    24: (
        {
            "idempotency": 1.7,
            "idempotency-key": 1.7,
            "backoff": 1.5,
            "jitter": 1.4,
            "retries": 1.4,
            "retrying": 1.4,
            "503": 1.3,
        },
        {"idempotency key": 1.7, "exponential backoff": 1.5},
    ),
    25: (
        {
            "reranker": 1.7,
            "reranking": 1.7,
            "cross-encoder": 1.6,
            "bi-encoder": 1.6,
            "ann": 1.3,
        },
        {"cross encoder": 1.6, "bi encoder": 1.6},
    ),
    26: (
        {
            "gate": 1.5,
            "regression": 1.6,
            "baseline": 1.5,
            "baseline.json": 1.6,
            "mrr": 1.4,
            "recall@1": 1.4,
            "recall@5": 1.4,
            "flaky": 1.3,
            "jitter": 1.1,
        },
        {"ci gate": 1.7, "regression gate": 1.7},
    ),
    27: (
        {
            "caching": 1.3,
            "caches": 1.3,
            "negated": 1.6,
            "threshold": 1.3,
            "thresholds": 1.3,
            "tls": 1.5,
            "cross-contamination": 1.5,
            "acl": 1.3,
        },
        {"semantic cache": 1.7, "semantic caching": 1.7, "cosine similarity": 1.4},
    ),
    28: (
        {
            "fsm": 1.7,
            "constrained": 1.6,
            "grammars": 1.5,
            "pydantic": 1.4,
            "logit-masking": 1.5,
            "schema": 1.3,
        },
        {"constrained decoding": 1.7, "json schema": 1.6},
    ),
    29: (
        {
            "safetensors": 1.8,
            "mmap": 1.6,
            "pickle": 1.5,
            "zero-copy": 1.6,
            "checkpoint": 1.3,
        },
        {"weight loading": 1.5},
    ),
    30: (
        {
            "dlq": 1.8,
            "dead-letter": 1.8,
            "poison": 1.7,
            "pill": 1.7,
            "poison-pill": 1.8,
            "unprocessable": 1.7,
            "maxreceivecount": 1.6,
            "diverted": 1.5,
            "worker": 1.3,
            "stream": 1.3,
            "blocking": 1.3,
            "kafka": 1.2,
            "sqs": 1.2,
            "replay": 1.2,
        },
        {
            "dead-letter queue": 1.8,
            "poison pill": 1.8,
            "worker messages": 1.6,
            "retry failures": 1.6,
        },
    ),
    31: (
        {
            "fastapi": 1.7,
            "uvicorn": 1.6,
            "anyio": 1.6,
            "threadpool": 1.6,
            "coroutines": 1.5,
            "event-loop": 1.6,
        },
        {"event loop": 1.6},
    ),
    32: (
        {
            "docker": 1.7,
            "dockerfile": 1.7,
            "dockerignore": 1.6,
            "multi-stage": 1.6,
            "non-root": 1.6,
            "unprivileged": 1.5,
            "cve": 1.4,
        },
        {"non root": 1.6},
    ),
    33: (
        {
            "oidc": 1.8,
            "pypi": 1.6,
            "workflow_dispatch": 1.5,
            "id-token": 1.6,
            "publishing": 1.5,
        },
        {"trusted publishing": 1.7},
    ),
    34: (
        {
            "bm25": 1.7,
            "okapi": 1.7,
            "k1": 1.6,
            "lexical": 1.4,
            "term-frequency": 1.4,
            "saturation": 1.3,
        },
        {"okapi bm25": 1.8},
    ),
    35: (
        {
            "tie-breaking": 1.8,
            "deterministic": 1.3,
            "reproducible": 1.4,
            "reproducibility": 1.4,
            "bit-for-bit": 1.5,
            "flips": 1.3,
        },
        {"deterministic tie-breaking": 1.8},
    ),
    36: (
        {
            "bge-small": 1.7,
            "384-dim": 1.6,
            "384-dimensional": 1.6,
            "mteb": 1.6,
            "embeddings": 1.3,
        },
        {"local rag": 1.5},
    ),
    37: (
        {
            "pii": 1.7,
            "dlp": 1.7,
            "redaction": 1.7,
            "luhn": 1.5,
            "ssns": 1.5,
            "rehydrated": 1.5,
        },
        {"pii redaction": 1.7},
    ),
    38: (
        {
            "sse": 1.7,
            "streaming": 1.6,
            "server-sent": 1.6,
            "x-accel-buffering": 1.6,
            "nginx": 1.4,
        },
        {"server-sent events": 1.7},
    ),
    39: (
        {
            "lost-in-the-middle": 1.8,
            "sandwich": 1.6,
            "reordering": 1.5,
            "multi-hop": 1.3,
        },
        {"context ordering": 1.6},
    ),
    40: (
        {
            "dcgm": 1.8,
            "ecc": 1.7,
            "dbe": 1.7,
            "double-bit": 1.7,
            "cordon": 1.6,
            "cordoning": 1.6,
            "xid": 1.5,
            "thermal": 1.4,
        },
        {"ecc double-bit": 1.7, "node cordoning": 1.6},
    ),
    41: (
        {
            "cosine": 1.4,
            "inner": 1.4,
            "l2": 1.5,
            "simd": 1.5,
            "avx-512": 1.5,
            "neon": 1.5,
        },
        {"l2 distance": 1.6},
    ),
    42: (
        {
            "shadow": 1.7,
            "shadowed": 1.6,
            "mirroring": 1.6,
            "mirrors": 1.6,
            "envoy": 1.6,
            "blast": 1.3,
        },
        {"shadow traffic": 1.7},
    ),
    43: (
        {
            "ingestion": 1.6,
            "backpressure": 1.7,
            "checkpointing": 1.6,
            "micro-batches": 1.5,
            "offsets": 1.3,
        },
        {"batch embedding": 1.5},
    ),
    44: (
        {
            "contamination": 1.7,
            "holdout": 1.7,
            "memorized": 1.5,
            "adjudications": 1.5,
            "inflates": 1.4,
        },
        {"dataset contamination": 1.7},
    ),
    45: (
        {
            "sigterm": 1.7,
            "graceful": 1.6,
            "draining": 1.6,
            "drain": 1.5,
            "prestop": 1.6,
            "terminationgraceperiodseconds": 1.7,
        },
        {"graceful shutdown": 1.7},
    ),
    46: (
        {
            "token-budget": 1.7,
            "truncating": 1.5,
            "truncation": 1.5,
            "400": 1.3,
            "context-length": 1.5,
            "allocations": 1.3,
            "allocation": 1.4,
        },
        {"token budget": 1.7, "cheap tier": 1.4},
    ),
    47: (
        {
            "citation": 1.5,
            "citations": 1.5,
            "faithfulness": 1.5,
            "verification": 1.5,
            "numeric": 1.5,
            "ungrounded": 1.5,
            "span": 1.3,
        },
        {"citation verification": 1.7, "numeric span": 1.6},
    ),
    48: (
        {
            "cold-start": 1.7,
            "cold": 1.2,
            "snapshot": 1.6,
            "snapshots": 1.6,
            "pre-hydrating": 1.6,
            "cuda": 1.4,
            "pvcs": 1.5,
        },
        {"cuda graphs": 1.6, "cold start": 1.6},
    ),
    49: (
        {
            "x-request-id": 1.8,
            "correlation": 1.6,
            "exemplars": 1.5,
            "propagating": 1.4,
            "root-cause": 1.3,
        },
        {"request-id propagation": 1.7},
    ),
}


def build_vectors(corpus_path: Path, out_path: Path) -> None:
    """Build semantic projection tables and precomputed chunk vectors."""
    chunks = load_corpus(corpus_path)

    term_weights: dict[str, list[float]] = {}
    bigram_weights: dict[str, list[float]] = {}

    for axis, (uni_map, bi_map) in CONCEPT_CLUSTERS.items():
        for term, weight in uni_map.items():
            vec = term_weights.setdefault(term, [0.0] * CONCEPT_DIM)
            vec[axis] += weight
        for bg, weight in bi_map.items():
            vec = bigram_weights.setdefault(bg, [0.0] * CONCEPT_DIM)
            vec[axis] += weight

    fallback = HashEmbedder(dim=RESIDUAL_DIM)
    chunk_vectors: dict[str, list[float]] = {}

    for chunk in chunks:
        full_text = f"{chunk.title} {chunk.text} {' '.join(chunk.tags)}"
        tokens = tokenize(full_text)
        bgs = bigrams(tokens)
        concept_vec = [0.0] * CONCEPT_DIM
        matched = 0

        for tok in tokens:
            w = term_weights.get(tok)
            if w is not None:
                matched += 1
                for i, val in enumerate(w):
                    concept_vec[i] += val

        for bg in bgs:
            w = bigram_weights.get(bg)
            if w is not None:
                matched += 1
                for i, val in enumerate(w):
                    concept_vec[i] += 1.5 * val

        hash_vec = fallback.embed(full_text)
        res_weight = 0.12 if matched > 0 else 1.0
        combined = l2_normalize(concept_vec) + [res_weight * x for x in hash_vec]
        normed = [round(x, 6) for x in l2_normalize(combined)]
        if math.isclose(sum(v * v for v in normed), 0.0, abs_tol=1e-9):
            normed = [round(x, 6) for x in l2_normalize(fallback.embed(full_text) + [0.0] * CONCEPT_DIM)]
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
