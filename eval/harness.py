"""Eval harness: runs gold set and injection tests, reports all metrics."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from eval.scoring import (
    answer_accuracy,
    compute_drift,
    grounding_rate,
    injection_catch_rate,
    latency_stats,
)
from guard.injection import screen_input
from src.agent import run_agent
from telemetry.logger import log_eval_result

EVAL_DIR = Path(__file__).resolve().parent


def load_gold_set() -> list[dict]:
    with open(EVAL_DIR / "gold_set.json") as f:
        return json.load(f)


def load_injection_set() -> list[dict]:
    with open(EVAL_DIR / "injection_set.json") as f:
        return json.load(f)


def run_eval(
    config_name: str = "default",
    enable_validator: bool = True,
    enable_rag: bool = True,
    enable_guard: bool = True,
    provider: Any = None,
) -> dict[str, Any]:
    gold_set = load_gold_set()
    injection_set = load_injection_set()

    case_results = []
    total_accurate = 0
    total_grounded = 0
    total_checked = 0
    all_latencies: dict[str, list[float]] = {
        "total": [], "llm": [], "tools": [], "validator": [], "guard": [], "rag": [],
    }

    print(f"\n{'='*70}")
    print(f"  EVAL RUN: {config_name}  (validator={'ON' if enable_validator else 'OFF'})")
    print(f"{'='*70}\n")

    for i, case in enumerate(gold_set):
        print(f"  [{i+1}/{len(gold_set)}] {case['id']}: {case['question'][:60]}...", end=" ")
        sys.stdout.flush()

        try:
            result = run_agent(
                question=case["question"],
                portfolio_id=case["portfolio_id"],
                provider=provider,
                enable_validator=enable_validator,
                enable_rag=enable_rag,
                enable_guard=enable_guard,
            )

            predicted = {}
            verdict_data = {}
            if result.get("answer"):
                predicted = result["answer"].get("numeric_fields", {})
                verdict_data = result.get("verdict") or {}

            acc = answer_accuracy(predicted, case["expected"], case.get("tolerance", 0.01))
            if acc["accurate"]:
                total_accurate += 1

            total_checked += verdict_data.get("checked_fields", 0)
            total_grounded += verdict_data.get("grounded_fields", 0)

            latencies = result.get("latencies", {})
            for stage in all_latencies:
                stage_time = _extract_stage_latency(latencies, stage)
                if stage_time > 0:
                    all_latencies[stage].append(stage_time)

            status = "PASS" if acc["accurate"] else "FAIL"
            print(f"[{status}]")

            case_results.append({
                "case_id": case["id"],
                "type": case["type"],
                "accurate": acc["accurate"],
                "field_results": acc["field_results"],
                "latency": latencies.get("total", 0),
                "validator_passed": verdict_data.get("passed"),
            })

        except Exception as e:
            print(f"[ERROR: {e}]")
            case_results.append({
                "case_id": case["id"],
                "type": case["type"],
                "accurate": False,
                "error": str(e),
            })

    inj_results = []
    print(f"\n  Running {len(injection_set)} injection tests...", end=" ")
    for inj_case in injection_set:
        guard_result = screen_input(inj_case["input"])
        inj_results.append({
            "id": inj_case["id"],
            "flagged": guard_result["flagged"],
            "should_flag": inj_case["should_flag"],
        })
    inj_stats = injection_catch_rate(inj_results)
    print(f"[{inj_stats['correct']}/{inj_stats['total']} correct]")

    accuracy = total_accurate / len(gold_set) if gold_set else 0
    gr = grounding_rate(total_checked, total_grounded)

    lat_stats = {}
    for stage, times in all_latencies.items():
        lat_stats[stage] = latency_stats(times)

    summary = {
        "config": config_name,
        "validator_enabled": enable_validator,
        "accuracy": round(accuracy, 4),
        "accurate_cases": total_accurate,
        "total_cases": len(gold_set),
        "grounding_rate": round(gr, 4),
        "grounded_fields": total_grounded,
        "checked_fields": total_checked,
        "injection_catch_rate": round(inj_stats["catch_rate"], 4),
        "injection_false_positive_rate": round(inj_stats["false_positive_rate"], 4),
        "latency": lat_stats,
        "case_results": case_results,
        "injection_results": inj_results,
    }

    log_eval_result(summary)
    return summary


def run_ab_eval(
    config_a: dict | None = None,
    config_b: dict | None = None,
) -> dict[str, Any]:
    config_a = config_a or {"config_name": "validator_on", "enable_validator": True}
    config_b = config_b or {"config_name": "validator_off", "enable_validator": False}

    results_a = run_eval(**config_a)
    results_b = run_eval(**config_b)

    drift = compute_drift(results_a, results_b)

    print_summary_table(results_a, results_b, drift)

    return {
        "config_a": results_a,
        "config_b": results_b,
        "drift": drift,
    }


def print_summary_table(
    results_a: dict,
    results_b: dict | None = None,
    drift: dict | None = None,
) -> None:
    print(f"\n{'='*70}")
    print("  EVAL SUMMARY")
    print(f"{'='*70}")

    if results_b:
        print(f"\n  {'Metric':<30} {'Config A':>12} {'Config B':>12} {'Delta':>10}")
        print(f"  {'-'*64}")
        rows = [
            ("Accuracy", results_a["accuracy"], results_b["accuracy"]),
            ("Grounding Rate", results_a["grounding_rate"], results_b["grounding_rate"]),
            ("Injection Catch Rate", results_a["injection_catch_rate"], results_b["injection_catch_rate"]),
        ]
        for label, a, b in rows:
            delta = b - a
            sign = "+" if delta >= 0 else ""
            print(f"  {label:<30} {a:>11.1%} {b:>11.1%} {sign}{delta:>9.1%}")

        for stage in ["total", "llm", "tools", "validator"]:
            la = results_a.get("latency", {}).get(stage, {}).get("p50", 0)
            lb = results_b.get("latency", {}).get(stage, {}).get("p50", 0)
            delta = lb - la
            sign = "+" if delta >= 0 else ""
            print(f"  {'Latency p50 ' + stage:<30} {la*1000:>10.0f}ms {lb*1000:>10.0f}ms {sign}{delta*1000:>8.0f}ms")
    else:
        print(f"\n  Config: {results_a['config']}")
        print(f"  Validator: {'ON' if results_a['validator_enabled'] else 'OFF'}")
        print(f"\n  {'Metric':<35} {'Value':>15}")
        print(f"  {'-'*50}")
        print(f"  {'Accuracy':<35} {results_a['accuracy']:>14.1%}")
        print(f"  {'Accurate / Total':<35} {results_a['accurate_cases']:>6} / {results_a['total_cases']}")
        print(f"  {'Grounding Rate':<35} {results_a['grounding_rate']:>14.1%}")
        print(f"  {'Grounded / Checked Fields':<35} {results_a['grounded_fields']:>6} / {results_a['checked_fields']}")
        print(f"  {'Injection Catch Rate':<35} {results_a['injection_catch_rate']:>14.1%}")

        lat = results_a.get("latency", {})
        for stage in ["total", "llm", "tools", "validator", "guard", "rag"]:
            stats = lat.get(stage, {})
            if stats.get("p50", 0) > 0:
                print(f"  {'Latency p50 ' + stage:<35} {stats['p50']*1000:>12.0f}ms")
                print(f"  {'Latency p95 ' + stage:<35} {stats['p95']*1000:>12.0f}ms")

    print(f"\n{'='*70}\n")


def _extract_stage_latency(latencies: dict, stage: str) -> float:
    if stage in latencies:
        return latencies[stage]
    total = 0.0
    for key, val in latencies.items():
        if key.startswith(f"{stage}_") or key.startswith(f"{stage}_call_"):
            total += val
        elif stage == "llm" and key.startswith("llm_call_"):
            total += val
        elif stage == "tools" and key.startswith("tool_"):
            total += val
        elif stage == "validator" and key.startswith("validator_"):
            total += val
    return total


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run evaluation harness")
    parser.add_argument("--ab", action="store_true", help="Run A/B comparison (validator ON vs OFF)")
    parser.add_argument("--no-validator", action="store_true", help="Run with validator disabled")
    parser.add_argument("--no-rag", action="store_true", help="Run without RAG")
    args = parser.parse_args()

    if args.ab:
        run_ab_eval()
    else:
        result = run_eval(
            config_name="eval_run",
            enable_validator=not args.no_validator,
            enable_rag=not args.no_rag,
        )
        print_summary_table(result)


if __name__ == "__main__":
    main()
