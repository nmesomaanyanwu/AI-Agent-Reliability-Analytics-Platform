"""Regression testing: store baselines, compare runs, detect regressions."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

BASELINE_DIR = Path(__file__).resolve().parent / "baselines"


def save_baseline(results: dict[str, Any], name: str = "latest") -> Path:
    """Save eval results as a named baseline."""
    BASELINE_DIR.mkdir(exist_ok=True)
    path = BASELINE_DIR / f"{name}.json"

    baseline = {
        "name": name,
        "timestamp": datetime.now().isoformat(),
        "accuracy": results.get("accuracy", 0),
        "grounding_rate": results.get("grounding_rate", 0),
        "injection_catch_rate": results.get("injection_catch_rate", 0),
        "total_cases": results.get("total_cases", 0),
        "accurate_cases": results.get("accurate_cases", 0),
        "latency_p50": results.get("latency", {}).get("total", {}).get("p50", 0),
        "latency_p95": results.get("latency", {}).get("total", {}).get("p95", 0),
        "case_results_summary": _summarize_cases(results.get("case_results", [])),
    }

    with open(path, "w") as f:
        json.dump(baseline, f, indent=2)

    with open(BASELINE_DIR / "latest.json", "w") as f:
        json.dump(baseline, f, indent=2)

    return path


def load_baseline(name: str = "latest") -> dict[str, Any] | None:
    """Load a named baseline."""
    path = BASELINE_DIR / f"{name}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def list_baselines() -> list[dict[str, Any]]:
    """List all saved baselines."""
    if not BASELINE_DIR.exists():
        return []
    baselines = []
    for path in sorted(BASELINE_DIR.glob("*.json")):
        with open(path) as f:
            data = json.load(f)
            baselines.append({
                "name": data.get("name", path.stem),
                "timestamp": data.get("timestamp", "unknown"),
                "accuracy": data.get("accuracy", 0),
                "total_cases": data.get("total_cases", 0),
            })
    return baselines


def check_regression(
    current: dict[str, Any],
    baseline_name: str = "latest",
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Check current results against a baseline for regressions."""
    baseline = load_baseline(baseline_name)
    if baseline is None:
        return {"status": "no_baseline", "message": "No baseline found to compare against."}

    thresholds = thresholds or {
        "accuracy": -0.05,
        "grounding_rate": -0.03,
        "injection_catch_rate": -0.05,
        "latency_p50": 2.0,  # 2x slowdown
    }

    regressions = []

    accuracy_delta = current.get("accuracy", 0) - baseline.get("accuracy", 0)
    if accuracy_delta < thresholds["accuracy"]:
        regressions.append({
            "metric": "accuracy",
            "baseline": baseline["accuracy"],
            "current": current.get("accuracy", 0),
            "delta": round(accuracy_delta, 4),
            "threshold": thresholds["accuracy"],
        })

    gr_delta = current.get("grounding_rate", 0) - baseline.get("grounding_rate", 0)
    if gr_delta < thresholds["grounding_rate"]:
        regressions.append({
            "metric": "grounding_rate",
            "baseline": baseline["grounding_rate"],
            "current": current.get("grounding_rate", 0),
            "delta": round(gr_delta, 4),
            "threshold": thresholds["grounding_rate"],
        })

    curr_latency = current.get("latency", {}).get("total", {}).get("p50", 0)
    base_latency = baseline.get("latency_p50", 0)
    if base_latency > 0 and curr_latency > base_latency * thresholds["latency_p50"]:
        regressions.append({
            "metric": "latency_p50",
            "baseline": base_latency,
            "current": curr_latency,
            "ratio": round(curr_latency / base_latency, 2),
            "threshold": f"{thresholds['latency_p50']}x",
        })

    new_failures = _find_new_failures(
        current.get("case_results", []),
        baseline.get("case_results_summary", {}),
    )

    return {
        "status": "regression" if regressions else "pass",
        "baseline_name": baseline_name,
        "baseline_timestamp": baseline.get("timestamp"),
        "regressions": regressions,
        "new_failures": new_failures,
    }


def _summarize_cases(case_results: list[dict]) -> dict[str, bool]:
    """Create a case_id → passed map for regression comparison."""
    return {
        c["case_id"]: c.get("accurate", False)
        for c in case_results
        if "case_id" in c
    }


def _find_new_failures(
    current_cases: list[dict],
    baseline_summary: dict[str, bool],
) -> list[str]:
    """Find cases that passed in baseline but fail now."""
    new_failures = []
    for case in current_cases:
        cid = case.get("case_id", "")
        if not case.get("accurate", False) and baseline_summary.get(cid, False):
            new_failures.append(cid)
    return new_failures
