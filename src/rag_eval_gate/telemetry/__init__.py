"""Telemetry traces, structured logging, and Prometheus metrics."""

from rag_eval_gate.telemetry.metrics import MetricsRegistry, emit_structured_log

__all__ = ["MetricsRegistry", "emit_structured_log"]
