"""Structured per-request traces, JSON logging, and Prometheus /metrics exposition."""

from __future__ import annotations

import json
import logging
import threading

from rag_eval_gate.models import RequestTrace, RouteTier

_LOGGER = logging.getLogger("rag_eval_gate.trace")

_LATENCY_BUCKETS_MS: tuple[float, ...] = (1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 1000.0)


def emit_structured_log(trace: RequestTrace) -> None:
    """Emit a single-line JSON structured trace log."""
    _LOGGER.info(json.dumps(trace.model_dump(mode="json"), separators=(",", ":")))


class MetricsRegistry:
    """Thread-safe in-memory telemetry collector exposing Prometheus text metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests_total = 0
        self._abstentions_total = 0
        self._fallbacks_total = 0
        self._tier_counts: dict[RouteTier, int] = {
            RouteTier.CHEAP: 0,
            RouteTier.FRONTIER: 0,
            RouteTier.ABSTAIN: 0,
        }
        self._cost_usd_total = 0.0
        self._tokens_in_total = 0
        self._tokens_out_total = 0
        self._total_ms_sum = 0.0
        self._router_ms_sum = 0.0
        self._total_ms_buckets: dict[float, int] = dict.fromkeys(_LATENCY_BUCKETS_MS, 0)

    def record(self, trace: RequestTrace) -> None:
        """Record a completed RequestTrace."""
        with self._lock:
            self._requests_total += 1
            self._tier_counts[trace.route_tier] = (
                self._tier_counts.get(trace.route_tier, 0) + 1
            )
            if trace.abstained:
                self._abstentions_total += 1
            if trace.fallback_used:
                self._fallbacks_total += 1
            self._cost_usd_total += trace.estimated_cost_usd
            self._tokens_in_total += trace.tokens_in
            self._tokens_out_total += trace.tokens_out
            self._total_ms_sum += trace.total_ms
            self._router_ms_sum += trace.router_ms
            for bound in _LATENCY_BUCKETS_MS:
                if trace.total_ms <= bound:
                    self._total_ms_buckets[bound] += 1

    def render_prometheus(self) -> str:
        """Render metrics in Prometheus 0.0.4 text exposition format."""
        with self._lock:
            lines: list[str] = [
                "# HELP rag_eval_requests_total Total RAG query requests processed.",
                "# TYPE rag_eval_requests_total counter",
                f"rag_eval_requests_total {self._requests_total}",
                "# HELP rag_eval_route_tier_total Requests routed to each execution tier.",
                "# TYPE rag_eval_route_tier_total counter",
            ]
            for tier in (RouteTier.CHEAP, RouteTier.FRONTIER, RouteTier.ABSTAIN):
                lines.append(
                    f'rag_eval_route_tier_total{{tier="{tier.value}"}} '
                    f"{self._tier_counts.get(tier, 0)}"
                )
            lines.extend(
                [
                    "# HELP rag_eval_abstentions_total Total abstained/refused responses.",
                    "# TYPE rag_eval_abstentions_total counter",
                    f"rag_eval_abstentions_total {self._abstentions_total}",
                    "# HELP rag_eval_fallbacks_total Total requests that used client fallback.",
                    "# TYPE rag_eval_fallbacks_total counter",
                    f"rag_eval_fallbacks_total {self._fallbacks_total}",
                    "# HELP rag_eval_cost_usd_total Cumulative estimated LLM cost in USD.",
                    "# TYPE rag_eval_cost_usd_total counter",
                    f"rag_eval_cost_usd_total {self._cost_usd_total:.8f}",
                    "# HELP rag_eval_tokens_total Cumulative input/output token counts.",
                    "# TYPE rag_eval_tokens_total counter",
                    f'rag_eval_tokens_total{{direction="in"}} {self._tokens_in_total}',
                    f'rag_eval_tokens_total{{direction="out"}} {self._tokens_out_total}',
                    "# HELP rag_eval_router_latency_ms_sum Cumulative router latency in ms.",
                    "# TYPE rag_eval_router_latency_ms_sum counter",
                    f"rag_eval_router_latency_ms_sum {self._router_ms_sum:.4f}",
                    "# HELP rag_eval_request_latency_ms End-to-end request latency histogram.",
                    "# TYPE rag_eval_request_latency_ms histogram",
                ]
            )
            for bound in _LATENCY_BUCKETS_MS:
                lines.append(
                    f'rag_eval_request_latency_ms_bucket{{le="{bound:g}"}} '
                    f"{self._total_ms_buckets[bound]}"
                )
            lines.append(
                f'rag_eval_request_latency_ms_bucket{{le="+Inf"}} {self._requests_total}'
            )
            lines.append(f"rag_eval_request_latency_ms_sum {self._total_ms_sum:.4f}")
            lines.append(f"rag_eval_request_latency_ms_count {self._requests_total}")
            return "\n".join(lines) + "\n"
