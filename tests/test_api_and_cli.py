"""Integration tests for FastAPI endpoints and rag-eval CLI subcommands."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from rag_eval_gate.api import create_app
from rag_eval_gate.cli import main as cli_main
from rag_eval_gate.data_paths import resolve_evals_dir
from rag_eval_gate.pipeline import RAGPipeline


def test_fastapi_endpoints_and_telemetry() -> None:
    edir = resolve_evals_dir()
    pipeline = RAGPipeline.from_evals_dir(edir)
    app = create_app(pipeline=pipeline, evals_dir=edir)

    with TestClient(app) as client:
        health = client.get("/healthz", headers={"X-Request-ID": "health-01"})
        assert health.status_code == 200
        assert health.headers["X-Request-ID"] == "health-01"
        assert health.json()["corpus_chunks"] == 50

        # Answerable semantic query
        q_ok = client.post(
            "/v1/query",
            json={
                "query": "How can I cut graphics card memory consumption during long sequence LLM inference?",
                "mode": "hybrid_rerank",
                "top_k": 5,
                "budget_usd": 0.05,
            },
            headers={"X-Request-ID": "req-sem-01"},
        )
        assert q_ok.status_code == 200
        assert q_ok.headers["X-Request-ID"] == "req-sem-01"
        body_ok = q_ok.json()
        assert body_ok["abstained"] is False
        assert body_ok["route"]["tier"] == "cheap"
        assert body_ok["citations"][0]["doc_id"] == "doc_02"
        assert "[doc_02#c02]" in body_ok["answer"]

        # Unanswerable query triggers abstention
        q_abs = client.post(
            "/v1/query",
            json={
                "query": "What is the SAP S/4HANA ABAP RFC connector port number for payroll ledger sync?",
                "mode": "hybrid_rerank",
            },
        )
        assert q_abs.status_code == 200
        assert q_abs.headers.get("X-Request-ID")
        body_abs = q_abs.json()
        assert body_abs["abstained"] is True
        assert body_abs["route"]["tier"] == "abstain"
        assert body_abs["citations"] == []

        # Validation error on empty query
        bad = client.post("/v1/query", json={"query": ""})
        assert bad.status_code == 422

        # Eval run endpoint with ablations
        ev = client.post(
            "/v1/eval/run",
            json={"mode": "hybrid_rerank", "include_ablations": True},
        )
        assert ev.status_code == 200
        ev_body = ev.json()
        assert len(ev_body["ablations"]) == 4
        assert ev_body["metrics"]["recall_at_5"] == 1.0

        # Prometheus metrics exposition
        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "rag_eval_requests_total" in prom.text
        assert 'rag_eval_route_tier_total{tier="abstain"}' in prom.text
        assert "rag_eval_request_latency_ms_bucket" in prom.text


def test_cli_query_eval_and_bench_json(capsys: object) -> None:
    from _pytest.capture import CaptureFixture

    cap = capsys
    assert isinstance(cap, CaptureFixture)

    assert cli_main(["query", "What block size does PagedAttention use?", "--json"]) == 0
    q_data = json.loads(cap.readouterr().out)
    assert q_data["citations"][0]["doc_id"] == "doc_01"

    assert cli_main(["eval", "--mode", "hybrid_rerank", "--json"]) == 0
    ev_data = json.loads(cap.readouterr().out)
    assert ev_data["metrics"]["num_cases"] == 30

    assert cli_main(["bench", "--iterations", "60", "--json"]) == 0
    bench_data = json.loads(cap.readouterr().out)
    assert bench_data["iterations"] == 60
    assert bench_data["router_p95_ms"] < 15.0
