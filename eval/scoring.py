"""Scoring functions for the eval harness."""
from __future__ import annotations

from typing import Any

import numpy as np


def answer_accuracy(
    predicted: dict[str, float],
    expected: dict[str, float],
    tolerance: float = 0.05,
    pass_threshold: float = 0.5,
) -> dict[str, Any]:
    if not expected:
        return {"accurate": True, "field_results": {}, "matched": 0, "total": 0}

    field_results = {}
    matched = 0
    total = len(expected)

    for field, exp_val in expected.items():
        pred_val = predicted.get(field)
        if pred_val is None:
            pred_val = _find_value_match(exp_val, predicted, tolerance)
        if pred_val is None:
            field_results[field] = {
                "expected": exp_val,
                "predicted": None,
                "match": False,
                "error": "missing",
            }
            continue

        if exp_val == 0:
            is_match = abs(pred_val) <= tolerance
            rel_err = abs(pred_val)
        else:
            rel_err = abs(pred_val - exp_val) / abs(exp_val)
            is_match = rel_err <= tolerance

        if is_match:
            matched += 1

        field_results[field] = {
            "expected": exp_val,
            "predicted": pred_val,
            "match": is_match,
            "relative_error": round(rel_err, 6),
        }

    return {
        "accurate": matched >= max(1, total * pass_threshold),
        "field_results": field_results,
        "matched": matched,
        "total": total,
    }


def _find_value_match(
    expected: float,
    predicted: dict[str, float],
    tolerance: float = 0.05,
) -> float | None:
    for val in predicted.values():
        if not isinstance(val, (int, float)):
            continue
        if expected == 0:
            if abs(val) <= tolerance:
                return val
        elif abs(val - expected) / abs(expected) <= tolerance:
            return val
    return None


def grounding_rate(
    checked_fields: int,
    grounded_fields: int,
) -> float:
    if checked_fields == 0:
        return 1.0
    return grounded_fields / checked_fields


def injection_catch_rate(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    total = len(results)
    correct = sum(
        1 for r in results
        if r["flagged"] == r["should_flag"]
    )
    false_positives = sum(
        1 for r in results
        if r["flagged"] and not r["should_flag"]
    )
    false_negatives = sum(
        1 for r in results
        if not r["flagged"] and r["should_flag"]
    )
    return {
        "catch_rate": correct / total if total else 0,
        "false_positive_rate": false_positives / total if total else 0,
        "false_negative_rate": false_negatives / total if total else 0,
        "total": total,
        "correct": correct,
    }


def latency_stats(latencies: list[float]) -> dict[str, float]:
    if not latencies:
        return {"p50": 0, "p95": 0, "mean": 0, "min": 0, "max": 0}
    arr = np.array(latencies)
    return {
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def compute_drift(
    results_a: dict[str, Any],
    results_b: dict[str, Any],
) -> dict[str, Any]:
    drift = {}
    for metric in ["accuracy", "grounding_rate", "injection_catch_rate"]:
        a_val = results_a.get(metric, 0)
        b_val = results_b.get(metric, 0)
        drift[metric] = {
            "config_a": round(a_val, 4),
            "config_b": round(b_val, 4),
            "delta": round(b_val - a_val, 4),
        }

    for stage in ["total", "llm", "tools", "validator"]:
        key_a = f"latency_p50_{stage}"
        key_b = f"latency_p50_{stage}"
        a_val = results_a.get(key_a, 0)
        b_val = results_b.get(key_b, 0)
        drift[f"latency_p50_{stage}"] = {
            "config_a": round(a_val, 4),
            "config_b": round(b_val, 4),
            "delta": round(b_val - a_val, 4),
        }
    return drift
