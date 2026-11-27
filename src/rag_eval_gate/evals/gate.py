"""Deterministic CI regression gate comparing current eval metrics against baseline.json."""

from __future__ import annotations

from typing import Any

from rag_eval_gate.models import EvalMetrics, GateCheck, GateResult

# (metric_field, allowed_drop_for_higher_is_better)
_MIN_METRIC_RULES: tuple[tuple[str, float], ...] = (
    ("recall_at_1", 0.02),
    ("recall_at_5", 0.02),
    ("mrr", 0.02),
    ("citation_faithfulness", 0.02),
    ("refusal_accuracy", 0.02),
    ("router_tier_accuracy", 0.03),
)


def evaluate_gate(
    current: EvalMetrics,
    baseline: dict[str, Any],
    cost_tolerance_ratio: float = 0.15,
) -> GateResult:
    """Compare deterministic quality and cost metrics against committed baseline.json.

    Latency (p50/p95) is reported as advisory only so CI never flakes on CPU jitter.
    """
    checks: list[GateCheck] = []
    all_passed = True

    current_map = current.model_dump()
    for field, allowed_drop in _MIN_METRIC_RULES:
        base_val = float(baseline[field])
        curr_val = float(current_map[field])
        min_allowed = round(max(0.0, base_val - allowed_drop), 4)
        passed = curr_val >= min_allowed
        if not passed:
            all_passed = False
        checks.append(
            GateCheck(
                metric=field,
                baseline=round(base_val, 4),
                current=round(curr_val, 4),
                min_allowed=min_allowed,
                passed=passed,
            )
        )

    base_cost = float(baseline["simulated_cost_per_1k_usd"])
    curr_cost = float(current.simulated_cost_per_1k_usd)
    max_cost = round(base_cost * (1.0 + cost_tolerance_ratio) + 0.05, 4)
    cost_passed = curr_cost <= max_cost
    if not cost_passed:
        all_passed = False
    checks.append(
        GateCheck(
            metric="simulated_cost_per_1k_usd",
            baseline=round(base_cost, 4),
            current=round(curr_cost, 4),
            max_allowed=max_cost,
            passed=cost_passed,
        )
    )

    advisory_latency = {
        "p50_ms": current.p50_ms,
        "p95_ms": current.p95_ms,
        "router_p50_ms": current.router_p50_ms,
        "router_p95_ms": current.router_p95_ms,
    }

    return GateResult(
        passed=all_passed,
        checks=checks,
        current_metrics=current,
        advisory_latency=advisory_latency,
    )
