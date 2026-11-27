# rag-eval-gate

Deterministic Hybrid RAG (`BM25 + Semantic Dense + RRF + Rerank`), `<15 ms` local confidence/cost router, grounded `[doc_id#chunk_id]` citations, FastAPI service, and a non-flaky CI evaluation regression gate.

## Why `rag-eval-gate`?

- **Zero-key deterministic local execution**: Runs end-to-end offline using Okapi BM25, precomputed semantic concept embeddings (`evals/corpus_vectors.json`) with `HashEmbedder` fallback, and a grounded extractive responder (`DeterministicExtractiveClient`).
- **Sub-millisecond confidence + cost routing**: `ConfidenceCostRouter` evaluates 8 numeric query and retrieval-confidence features (`<1 ms` p95) to route requests to `cheap`, `frontier`, or `abstain` while enforcing per-request USD budget caps.
- **Resilient live LLM egress**: `OpenAICompatibleClient` adds strict timeouts, `Idempotency-Key` + `X-Request-ID` propagation, bounded exponential retries on HTTP `429`/`5xx`, automatic `frontier -> cheap` downgrade, and extractive fallback on failure.
- **Non-flaky CI eval gate**: `rag-eval gate` fails builds on deterministic quality or simulated-cost regressions against `evals/baseline.json` while keeping latency (`p50`/`p95`) strictly advisory.

## Measured Ablations & Benchmarks

All numbers below were measured directly from `rag-eval eval --ablation`, `rag-eval gate`, and `rag-eval bench --iterations 300` on the 50-document AI-infra corpus (`evals/corpus.jsonl`) and 30 golden queries (`evals/golden.jsonl`).

### Retrieval Mode Ablation (`rag-eval eval --ablation`)

| Mode | Recall@1 | Recall@5 | MRR | Citation Faithfulness | Refusal Accuracy | Router Tier Acc | Sim $/1k | Savings vs Frontier | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.6667 | 0.7917 | 0.7083 | 0.7333 | 0.7333 | 0.7333 | $0.419 | 79.76% | 0.136 | 0.221 |
| `dense` | 0.8750 | 1.0000 | 0.9375 | 0.9979 | 1.0000 | 0.9667 | $0.702 | 69.53% | 0.585 | 0.677 |
| `hybrid` | 0.6667 | 0.9167 | 0.7778 | 0.9000 | 0.9000 | 0.9000 | $0.597 | 73.06% | 0.693 | 0.804 |
| `hybrid_rerank` | **0.9167** | **1.0000** | **0.9583** | **1.0000** | **1.0000** | **1.0000** | **$0.575** | **74.47%** | **1.219** | **1.439** |

`hybrid_rerank` outperforms both `bm25` (**+25.0 pp** Recall@1, **+20.83 pp** Recall@5, **+0.2500** MRR) and `dense` (**+4.17 pp** Recall@1, **+0.0208** MRR, **18.1% lower cost**) by pairing exact lexical precision on rare configuration identifiers with semantic recall on paraphrase queries.

### Regression Gate (`rag-eval gate`, `hybrid_rerank`, 30 cases)

| Metric | Baseline | Current | Gate Bound | Status |
|---|---:|---:|---:|---|
| `recall_at_1` | 0.9167 | 0.9167 | `>= 0.8967` | PASS |
| `recall_at_5` | 1.0000 | 1.0000 | `>= 0.9800` | PASS |
| `mrr` | 0.9583 | 0.9583 | `>= 0.9383` | PASS |
| `citation_faithfulness` | 1.0000 | 1.0000 | `>= 0.9800` | PASS |
| `refusal_accuracy` | 1.0000 | 1.0000 | `>= 0.9800` | PASS |
| `router_tier_accuracy` | 1.0000 | 1.0000 | `>= 0.9700` | PASS |
| `simulated_cost_per_1k_usd` | 0.5753 | 0.5753 | `<= 0.7116` | PASS |

### Latency & Cost Benchmark (`rag-eval bench --iterations 300`)

| Metric | Measured Value |
|---|---:|
| Throughput (`hybrid_rerank`) | `830.57 qps` |
| End-to-End `p50` / `p95` | `1.1700 ms` / `1.3438 ms` |
| Router `p50` / `p95` | `0.0553 ms` / `0.0690 ms` |
| Simulated Cost / 1,000 Requests | `$0.5753` |
| Always-Frontier Cost / 1,000 Requests | `$2.2537` |
| Cost Savings | `74.47%` |

## Quickstart

```bash
uv sync --python 3.12 --extra dev
uv run rag-eval query "How can I cut graphics card memory consumption during long sequence LLM inference?"
uv run rag-eval eval --ablation
uv run rag-eval gate
uv run rag-eval bench --iterations 300
```

Start the FastAPI service:

```bash
uv run rag-eval serve --host 0.0.0.0 --port 8000
```

Endpoints:
- `POST /v1/query` — Retrieve, route, generate grounded answer with `[doc_id#chunk_id]` citations, and emit trace telemetry (`X-Request-ID`).
- `POST /v1/eval/run` — Execute golden suite and optional 4-mode ablation report.
- `GET /healthz` — Corpus chunk count and active embedder status.
- `GET /metrics` — Prometheus text exposition (`rag_eval_requests_total`, `rag_eval_route_tier_total`, `rag_eval_cost_usd_total`, `rag_eval_request_latency_ms_bucket`).

## Reusable GitHub Action

Gate pull requests in any repository using `action.yml`:

```yaml
- uses: aisona-lab/rag-eval-gate@main
  with:
    mode: hybrid_rerank
    baseline: evals/baseline.json
    evals-dir: evals
```

## Docker

```bash
docker compose up --build
```

Runs as unprivileged UID `10001` on a multi-stage `python:3.12-slim` image with read-only root filesystem.

## Development & Optional `[ml]` Extra

```bash
uv sync --python 3.12 --extra dev --extra ml
uv run ruff check .
uv run mypy src
uv run pytest -q
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for component boundaries and design details.
