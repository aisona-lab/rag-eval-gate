# Architecture

`rag-eval-gate` is a deterministic, zero-key-ready Hybrid RAG pipeline paired with a sub-millisecond confidence/cost router, grounded citation generator, FastAPI service, and non-flaky CI regression gate.

## Data Flow

```text
QueryRequest (query, mode, top_k, budget_usd)
  │
  ├─► BM25Index (Okapi k1=1.5, b=0.75, (-score, chunk_id, doc_id))
  │
  ├─► DenseIndex (CachedSemanticEmbedder over evals/corpus_vectors.json + HashEmbedder fallback)
  │
  ├─► Reciprocal Rank Fusion (k=60, w_bm25=1.0, w_dense=1.25)
  │
  ├─► DeterministicReranker (norm_rrf + dense_sim + IDF coverage + title + bigrams)
  │
  ├─► ConfidenceCostRouter (<1 ms p95 linear/ONNX classifier over 8 features)
  │     ├── low evidence / budget exhausted ──► abstain ($0)
  │     ├── high complexity & budget allows  ──► frontier
  │     └── direct / budget-capped           ──► cheap
  │
  ├─► LLMClient
  │     ├── Offline: DeterministicExtractiveClient ([doc_id#chunk_id] citations + refusal)
  │     └── Live:    OpenAICompatibleClient (timeout + retries on 429/5xx + Idempotency-Key + fallback)
  │
  └─► Telemetry (RequestTrace JSON log + Prometheus /metrics + X-Request-ID)
```

## Key Design Decisions

1. **Strict Determinism**: All rankings (`BM25Index`, `DenseIndex`, `reciprocal_rank_fusion`, `DeterministicReranker`) sort by `(-score, chunk_id, doc_id)`, eliminating hash-order Recall@1 flips across runs.
2. **Offline Semantic Embeddings Without Heavy Models**: `CachedSemanticEmbedder` loads precomputed unit vectors and a domain-concept projection matrix from `evals/corpus_vectors.json`, augmented with a `HashEmbedder` residual for unseen tokens. An optional `OnnxEmbedder` (`[ml]`) conforms to the same `Embedder` protocol.
3. **Sub-5 ms Local Router**: `ConfidenceCostRouter` extracts 8 numeric features (query length, multi-clause signal, analytical markers, top-1 score, top-1/top-2 margin, softmax entropy, max dense similarity, and top-1 lexical overlap) and evaluates a logistic decision boundary (or optional ONNX session) before any LLM call.
4. **Resilient Egress & Automatic Downgrade**: `OpenAICompatibleClient` enforces request timeouts, `Idempotency-Key` headers, bounded exponential backoff on HTTP `429`/`5xx`, automatic downgrade from `frontier` to `cheap`, and fallback to `DeterministicExtractiveClient` when upstream is unavailable or over budget.
5. **Non-Flaky CI Gate**: `rag-eval gate` enforces regression tolerances only on deterministic metrics (`recall_at_1`, `recall_at_5`, `mrr`, `citation_faithfulness`, `refusal_accuracy`, `router_tier_accuracy`, `simulated_cost_per_1k_usd`). Latency (`p50_ms`, `p95_ms`) is reported as advisory telemetry so shared CI CPU jitter never breaks builds.
