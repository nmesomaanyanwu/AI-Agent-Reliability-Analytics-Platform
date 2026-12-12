"""Extended eval metrics: tool selection accuracy, hallucination rate,
cost per answer, confidence intervals, and failure analysis."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def tool_selection_accuracy(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Check if the agent selected the correct tools for each case."""
    total = 0
    correct = 0
    details = []

    for case in results:
        expected_tools = set(case.get("expected_tools", []))
        actual_tools = set(case.get("tools_called", []))
        if not expected_tools:
            continue

        total += 1
        is_correct = expected_tools.issubset(actual_tools)
        if is_correct:
            correct += 1

        details.append({
            "case_id": case.get("case_id", "unknown"),
            "expected": sorted(expected_tools),
            "actual": sorted(actual_tools),
            "correct": is_correct,
            "extra_tools": sorted(actual_tools - expected_tools),
            "missing_tools": sorted(expected_tools - actual_tools),
        })

    return {
        "accuracy": correct / total if total > 0 else 0,
        "correct": correct,
        "total": total,
        "details": details,
    }


def hallucination_rate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Detect numeric values in the agent's answer not traceable to tool outputs."""
    total_values = 0
    ungrounded_values = 0
    hallucinated_cases = []

    for case in results:
        predicted = case.get("numeric_fields", {})
        tool_values = case.get("tool_output_values", set())
        expected = case.get("expected", {})

        for field, val in predicted.items():
            if not isinstance(val, (int, float)):
                continue
            total_values += 1

            is_grounded = False
            for ref in tool_values:
                if isinstance(ref, (int, float)) and ref != 0:
                    if abs(val - ref) / abs(ref) < 0.01:
                        is_grounded = True
                        break
                elif ref == 0 and abs(val) < 0.01:
                    is_grounded = True
                    break

            if not is_grounded:
                ungrounded_values += 1
                hallucinated_cases.append({
                    "case_id": case.get("case_id"),
                    "field": field,
                    "value": val,
                })

    return {
        "hallucination_rate": ungrounded_values / total_values if total_values > 0 else 0,
        "total_values": total_values,
        "ungrounded_values": ungrounded_values,
        "hallucinated_cases": hallucinated_cases[:20],
    }


def cost_per_answer(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Calculate average cost per answer from token counts."""
    costs = []
    total_input_tokens = 0
    total_output_tokens = 0

    for case in results:
        tokens = case.get("token_usage", {})
        input_tokens = tokens.get("input_tokens", 0)
        output_tokens = tokens.get("output_tokens", 0)
        total_input_tokens += input_tokens
        total_output_tokens += output_tokens

        cost = (input_tokens * 3.0 / 1_000_000) + (output_tokens * 15.0 / 1_000_000)
        costs.append(cost)

    return {
        "mean_cost_usd": np.mean(costs) if costs else 0,
        "total_cost_usd": sum(costs),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "cost_per_1k_cases": np.mean(costs) * 1000 if costs else 0,
    }


def confidence_interval(
    values: list[bool],
    confidence: float = 0.95,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap confidence interval for a binary metric (e.g., accuracy)."""
    if not values:
        return {"mean": 0, "ci_lower": 0, "ci_upper": 0, "std": 0}

    rng = np.random.default_rng(seed)
    arr = np.array(values, dtype=float)
    n = len(arr)

    boot_means = np.array([
        rng.choice(arr, size=n, replace=True).mean()
        for _ in range(n_bootstrap)
    ])

    alpha = 1 - confidence
    lower = float(np.percentile(boot_means, 100 * alpha / 2))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))

    return {
        "mean": float(arr.mean()),
        "ci_lower": round(lower, 4),
        "ci_upper": round(upper, 4),
        "std": round(float(boot_means.std()), 4),
        "n_samples": n,
    }


def wilson_interval(successes: int, total: int, z: float = 1.96) -> dict[str, float]:
    """Wilson score confidence interval — better for small samples than bootstrap."""
    if total == 0:
        return {"mean": 0, "ci_lower": 0, "ci_upper": 0}

    p_hat = successes / total
    denominator = 1 + z**2 / total
    center = (p_hat + z**2 / (2 * total)) / denominator
    margin = z * math.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * total)) / total) / denominator

    return {
        "mean": round(p_hat, 4),
        "ci_lower": round(max(0, center - margin), 4),
        "ci_upper": round(min(1, center + margin), 4),
    }


def failure_analysis(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Analyze failure patterns by type, category, and common errors."""
    failures = [r for r in results if not r.get("accurate", False)]
    total = len(results)

    by_type: dict[str, dict] = {}
    for case in results:
        ctype = case.get("type", "unknown")
        if ctype not in by_type:
            by_type[ctype] = {"total": 0, "failures": 0, "failure_cases": []}
        by_type[ctype]["total"] += 1
        if not case.get("accurate", False):
            by_type[ctype]["failures"] += 1
            by_type[ctype]["failure_cases"].append(case.get("case_id", "unknown"))

    for ctype, data in by_type.items():
        data["failure_rate"] = round(
            data["failures"] / data["total"], 4
        ) if data["total"] > 0 else 0

    error_categories: dict[str, int] = {}
    for f in failures:
        error = f.get("error", "")
        if "timeout" in str(error).lower():
            cat = "timeout"
        elif "missing" in str(error).lower():
            cat = "missing_field"
        elif f.get("field_results"):
            mismatches = sum(
                1 for v in f["field_results"].values()
                if not v.get("match", True)
            )
            if mismatches > 0:
                cat = "numeric_mismatch"
            else:
                cat = "below_threshold"
        else:
            cat = "other"
        error_categories[cat] = error_categories.get(cat, 0) + 1

    return {
        "total_failures": len(failures),
        "total_cases": total,
        "failure_rate": round(len(failures) / total, 4) if total > 0 else 0,
        "by_type": by_type,
        "error_categories": error_categories,
    }


def regression_comparison(
    baseline: dict[str, Any],
    current: dict[str, Any],
    significance_threshold: float = 0.05,
) -> dict[str, Any]:
    """Compare current results against a baseline for regression detection."""
    comparisons = {}

    for metric in ["accuracy", "grounding_rate", "injection_catch_rate"]:
        base_val = baseline.get(metric, 0)
        curr_val = current.get(metric, 0)
        delta = curr_val - base_val

        status = "improved" if delta > significance_threshold else \
                 "regressed" if delta < -significance_threshold else "stable"

        comparisons[metric] = {
            "baseline": round(base_val, 4),
            "current": round(curr_val, 4),
            "delta": round(delta, 4),
            "status": status,
        }

    regressions = [k for k, v in comparisons.items() if v["status"] == "regressed"]

    return {
        "comparisons": comparisons,
        "has_regressions": len(regressions) > 0,
        "regressed_metrics": regressions,
    }
