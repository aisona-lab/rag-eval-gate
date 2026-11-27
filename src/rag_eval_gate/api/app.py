"""FastAPI service exposing /v1/query, /v1/eval/run, /healthz, and /metrics."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse

from rag_eval_gate.data_paths import load_golden_evals, resolve_evals_dir
from rag_eval_gate.evals import run_eval_suite
from rag_eval_gate.models import EvalReport, EvalRunRequest, QueryRequest, QueryResponse
from rag_eval_gate.pipeline import RAGPipeline


def create_app(
    pipeline: RAGPipeline | None = None,
    evals_dir: Path | None = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    resolved_dir = evals_dir

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if getattr(application.state, "pipeline", None) is None:
            application.state.pipeline = RAGPipeline.from_evals_dir(
                evals_dir=resolved_dir,
                emit_logs=True,
            )
        if getattr(application.state, "evals_dir", None) is None:
            application.state.evals_dir = resolve_evals_dir(resolved_dir)
        yield

    application = FastAPI(
        title="rag-eval-gate",
        version="0.1.0",
        description="Deterministic Hybrid RAG, <15 ms confidence/cost router, and eval gate.",
        lifespan=lifespan,
    )
    if pipeline is not None:
        application.state.pipeline = pipeline
    if resolved_dir is not None:
        application.state.evals_dir = resolved_dir

    def _get_pipeline(req: Request) -> RAGPipeline:
        existing: RAGPipeline | None = getattr(req.app.state, "pipeline", None)
        if existing is None:
            existing = RAGPipeline.from_evals_dir(evals_dir=resolved_dir, emit_logs=True)
            req.app.state.pipeline = existing
        return existing

    def _get_evals_dir(req: Request) -> Path:
        existing: Path | None = getattr(req.app.state, "evals_dir", None)
        if existing is None:
            existing = resolve_evals_dir(resolved_dir)
            req.app.state.evals_dir = existing
        return existing

    @application.get("/healthz")
    def healthz(request: Request, response: Response) -> dict[str, object]:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        response.headers["X-Request-ID"] = req_id
        pipe = _get_pipeline(request)
        return {
            "status": "ok",
            "corpus_chunks": len(pipe.chunks),
            "embedder": pipe.dense.embedder_name,
        }

    @application.get("/metrics", response_class=PlainTextResponse)
    def metrics(request: Request, response: Response) -> PlainTextResponse:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        pipe = _get_pipeline(request)
        resp = PlainTextResponse(
            content=pipe.metrics_registry.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )
        resp.headers["X-Request-ID"] = req_id
        return resp

    @application.post("/v1/query", response_model=QueryResponse)
    def query_endpoint(
        payload: QueryRequest,
        request: Request,
        response: Response,
    ) -> QueryResponse:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        response.headers["X-Request-ID"] = req_id
        pipe = _get_pipeline(request)
        return pipe.query(payload, request_id=req_id)

    @application.post("/v1/eval/run", response_model=EvalReport)
    def eval_run_endpoint(
        payload: EvalRunRequest,
        request: Request,
        response: Response,
    ) -> EvalReport:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        response.headers["X-Request-ID"] = req_id
        pipe = _get_pipeline(request)
        edir = _get_evals_dir(request)
        cases = load_golden_evals(edir / "golden.jsonl")
        return run_eval_suite(
            pipeline=pipe,
            cases=cases,
            mode=payload.mode,
            include_ablations=payload.include_ablations,
            include_cases=payload.include_cases,
        )

    return application


app = create_app()
