"""CLI entrypoint for rag-eval (serve, query, eval, gate, bench)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from rag_eval_gate.data_paths import load_baseline, load_golden_evals, resolve_evals_dir
from rag_eval_gate.evals import evaluate_gate, evaluate_mode, percentile, run_eval_suite
from rag_eval_gate.models import QueryRequest, RetrievalMode, RouteTier
from rag_eval_gate.pipeline import RAGPipeline
from rag_eval_gate.routing.router import estimate_tier_cost_usd


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-eval",
        description="Deterministic Hybrid RAG pipeline, router, and eval regression gate.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_p = subparsers.add_parser("serve", help="Start the FastAPI server.")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--evals-dir", type=Path, default=None)

    query_p = subparsers.add_parser("query", help="Run a single RAG query.")
    query_p.add_argument("text", help="Query string.")
    query_p.add_argument(
        "--mode",
        type=RetrievalMode,
        choices=list(RetrievalMode),
        default=RetrievalMode.HYBRID_RERANK,
    )
    query_p.add_argument("--top-k", type=int, default=5)
    query_p.add_argument("--budget-usd", type=float, default=0.05)
    query_p.add_argument("--live", action="store_true")
    query_p.add_argument("--evals-dir", type=Path, default=None)
    query_p.add_argument("--json", action="store_true", dest="as_json")

    eval_p = subparsers.add_parser("eval", help="Run golden evaluation suite.")
    eval_p.add_argument(
        "--mode",
        type=RetrievalMode,
        choices=list(RetrievalMode),
        default=RetrievalMode.HYBRID_RERANK,
    )
    eval_p.add_argument("--ablation", action="store_true")
    eval_p.add_argument("--cases", action="store_true")
    eval_p.add_argument("--evals-dir", type=Path, default=None)
    eval_p.add_argument("--json", action="store_true", dest="as_json")

    gate_p = subparsers.add_parser("gate", help="Run deterministic CI regression gate.")
    gate_p.add_argument("--baseline", type=Path, default=None)
    gate_p.add_argument(
        "--mode",
        type=RetrievalMode,
        choices=list(RetrievalMode),
        default=RetrievalMode.HYBRID_RERANK,
    )
    gate_p.add_argument("--evals-dir", type=Path, default=None)
    gate_p.add_argument("--json", action="store_true", dest="as_json")

    bench_p = subparsers.add_parser("bench", help="Benchmark latency and simulated cost savings.")
    bench_p.add_argument("--iterations", type=int, default=150)
    bench_p.add_argument(
        "--mode",
        type=RetrievalMode,
        choices=list(RetrievalMode),
        default=RetrievalMode.HYBRID_RERANK,
    )
    bench_p.add_argument("--evals-dir", type=Path, default=None)
    bench_p.add_argument("--json", action="store_true", dest="as_json")

    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    from rag_eval_gate.api import create_app

    application = create_app(evals_dir=args.evals_dir)
    uvicorn.run(application, host=args.host, port=args.port)
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    pipeline = RAGPipeline.from_evals_dir(args.evals_dir)
    resp = pipeline.query(
        QueryRequest(
            query=args.text,
            mode=args.mode,
            top_k=args.top_k,
            budget_usd=args.budget_usd,
            use_live_llm=args.live,
        )
    )
    if args.as_json:
        print(resp.model_dump_json(indent=2))
        return 0

    print(f"request_id : {resp.request_id}")
    print(f"mode       : {resp.mode.value}")
    print(f"route      : {resp.route.tier.value} ({resp.route.reason}, {resp.route.latency_ms:.3f} ms)")
    print(f"abstained  : {resp.abstained}")
    print(f"citations  : {', '.join(c.qualified_id for c in resp.citations) or 'none'}")
    print(f"answer     : {resp.answer}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    edir = resolve_evals_dir(args.evals_dir)
    pipeline = RAGPipeline.from_evals_dir(edir)
    cases = load_golden_evals(edir / "golden.jsonl")
    report = run_eval_suite(
        pipeline=pipeline,
        cases=cases,
        mode=args.mode,
        include_ablations=args.ablation,
        include_cases=args.cases,
    )
    if args.as_json:
        print(report.model_dump_json(indent=2))
        return 0

    rows = report.ablations if report.ablations else [report.metrics]
    print(
        "mode           | recall@1 | recall@5 | MRR    | faith  | refusal | tier_acc | $/1k    | savings | p50_ms | p95_ms"
    )
    print(
        "---------------|----------|----------|--------|--------|---------|----------|---------|---------|--------|-------"
    )
    for m in rows:
        print(
            f"{m.mode.value:<14} | {m.recall_at_1:8.4f} | {m.recall_at_5:8.4f} | "
            f"{m.mrr:6.4f} | {m.citation_faithfulness:6.4f} | {m.refusal_accuracy:7.4f} | "
            f"{m.router_tier_accuracy:8.4f} | ${m.simulated_cost_per_1k_usd:6.3f} | "
            f"{m.cost_savings_pct:6.2f}% | {m.p50_ms:6.3f} | {m.p95_ms:6.3f}"
        )
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    edir = resolve_evals_dir(args.evals_dir)
    baseline_path = args.baseline or (edir / "baseline.json")
    baseline = load_baseline(baseline_path)
    pipeline = RAGPipeline.from_evals_dir(edir)
    cases = load_golden_evals(edir / "golden.jsonl")
    metrics, _ = evaluate_mode(pipeline, cases, mode=args.mode)
    result = evaluate_gate(metrics, baseline)

    if args.as_json:
        print(result.model_dump_json(indent=2))
    else:
        status = "PASS" if result.passed else "FAIL"
        print(f"RAG Eval Gate: {status} (mode={args.mode.value}, cases={metrics.num_cases})")
        print("metric                    | baseline | current  | bound            | status")
        print("--------------------------|----------|----------|------------------|-------")
        for chk in result.checks:
            bound = (
                f">= {chk.min_allowed:.4f}"
                if chk.min_allowed is not None
                else f"<= {chk.max_allowed:.4f}"
            )
            chk_status = "PASS" if chk.passed else "FAIL"
            print(
                f"{chk.metric:<25} | {chk.baseline:8.4f} | {chk.current:8.4f} | "
                f"{bound:<16} | {chk_status}"
            )
        print(
            f"advisory latency: p50={result.advisory_latency['p50_ms']:.3f}ms, "
            f"p95={result.advisory_latency['p95_ms']:.3f}ms, "
            f"router_p50={result.advisory_latency['router_p50_ms']:.3f}ms, "
            f"router_p95={result.advisory_latency['router_p95_ms']:.3f}ms"
        )
    return 0 if result.passed else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    edir = resolve_evals_dir(args.evals_dir)
    pipeline = RAGPipeline.from_evals_dir(edir)
    cases = load_golden_evals(edir / "golden.jsonl")
    iterations = max(1, int(args.iterations))

    e2e_latencies: list[float] = []
    router_latencies: list[float] = []
    sim_costs: list[float] = []
    frontier_costs: list[float] = []

    t_bench0 = time.perf_counter()
    for i in range(iterations):
        case = cases[i % len(cases)]
        resp = pipeline.query(
            QueryRequest(
                query=case.query,
                mode=args.mode,
                top_k=5,
                budget_usd=0.05,
                use_live_llm=False,
            ),
            request_id=f"bench-{i}",
        )
        e2e_latencies.append(resp.trace.total_ms)
        router_latencies.append(resp.trace.router_ms)
        sim_costs.append(resp.trace.estimated_cost_usd)
        frontier_costs.append(
            estimate_tier_cost_usd(
                RouteTier.FRONTIER,
                resp.trace.tokens_in,
                max(resp.trace.tokens_out, 110),
            )
        )
    wall_s = time.perf_counter() - t_bench0

    cost_1k = (sum(sim_costs) / iterations) * 1000.0
    frontier_1k = (sum(frontier_costs) / iterations) * 1000.0
    savings_pct = ((frontier_1k - cost_1k) / frontier_1k * 100.0) if frontier_1k > 0.0 else 0.0

    summary = {
        "mode": args.mode.value,
        "iterations": iterations,
        "throughput_qps": round(iterations / max(wall_s, 1e-6), 2),
        "e2e_p50_ms": percentile(e2e_latencies, 50.0),
        "e2e_p95_ms": percentile(e2e_latencies, 95.0),
        "router_p50_ms": percentile(router_latencies, 50.0),
        "router_p95_ms": percentile(router_latencies, 95.0),
        "simulated_cost_per_1k_usd": round(cost_1k, 4),
        "always_frontier_cost_per_1k_usd": round(frontier_1k, 4),
        "cost_savings_pct": round(savings_pct, 2),
    }

    if args.as_json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Benchmark ({summary['mode']}, {iterations} requests, {summary['throughput_qps']} qps)")
        print(f"  e2e_p50_ms                    : {summary['e2e_p50_ms']:.4f} ms")
        print(f"  e2e_p95_ms                    : {summary['e2e_p95_ms']:.4f} ms")
        print(f"  router_p50_ms                 : {summary['router_p50_ms']:.4f} ms")
        print(f"  router_p95_ms                 : {summary['router_p95_ms']:.4f} ms")
        print(f"  simulated_cost_per_1k_usd     : ${summary['simulated_cost_per_1k_usd']:.4f}")
        print(f"  always_frontier_cost_per_1k   : ${summary['always_frontier_cost_per_1k_usd']:.4f}")
        print(f"  cost_savings_pct              : {summary['cost_savings_pct']:.2f}%")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "query":
        return _cmd_query(args)
    if args.command == "eval":
        return _cmd_eval(args)
    if args.command == "gate":
        return _cmd_gate(args)
    if args.command == "bench":
        return _cmd_bench(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
