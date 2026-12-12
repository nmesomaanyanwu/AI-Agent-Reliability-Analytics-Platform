"""Tests for the extended eval framework: ground truth, case generation, metrics."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from eval.ground_truth import (
    compute_var_ground_truth,
    compute_pnl_ground_truth,
    compute_execution_ground_truth,
    compute_risk_ground_truth,
    compute_ground_truth,
)
from eval.case_generator import generate_all_cases, save_generated_cases
from eval.metrics import (
    tool_selection_accuracy,
    confidence_interval,
    wilson_interval,
    failure_analysis,
    regression_comparison,
)
from eval.regression import save_baseline, load_baseline, check_regression


class TestGroundTruth:
    def test_var_historical(self):
        result = compute_var_ground_truth("P001", 0.95, "historical")
        assert "var_pct" in result
        assert "var_dollar" in result
        assert result["var_pct"] > 0
        assert result["var_dollar"] > 0

    def test_var_parametric(self):
        result = compute_var_ground_truth("P001", 0.95, "parametric")
        assert result["var_pct"] > 0

    def test_var_different_confidence(self):
        r95 = compute_var_ground_truth("P001", 0.95, "historical")
        r99 = compute_var_ground_truth("P001", 0.99, "historical")
        assert r99["var_pct"] > r95["var_pct"]

    def test_pnl_negative_shock(self):
        result = compute_pnl_ground_truth("P001", {"JPM": -0.05})
        assert "total_pnl" in result
        assert result["total_pnl"] < 0

    def test_pnl_positive_shock(self):
        result = compute_pnl_ground_truth("P001", {"JPM": 0.10})
        assert result["total_pnl"] > 0

    def test_execution_impact(self):
        result = compute_execution_ground_truth("AAPL", "buy", 1000, "linear")
        assert "impact_bps" in result
        assert "estimated_cost" in result
        assert result["impact_bps"] >= 0

    def test_execution_larger_order_more_impact(self):
        small = compute_execution_ground_truth("AAPL", "buy", 100, "linear")
        large = compute_execution_ground_truth("AAPL", "buy", 10000, "linear")
        assert large["impact_bps"] > small["impact_bps"]

    def test_risk_contribution(self):
        result = compute_risk_ground_truth("P001", 0.95)
        assert "total_var" in result
        assert "diversification_ratio" in result
        assert result["diversification_ratio"] > 0

    def test_ground_truth_dispatch(self):
        var_case = {
            "type": "var", "portfolio_id": "P001",
            "confidence": 0.95, "method": "historical",
        }
        result = compute_ground_truth(var_case)
        assert "var_pct" in result

    def test_ground_truth_deterministic(self):
        r1 = compute_var_ground_truth("P001", 0.95, "historical")
        r2 = compute_var_ground_truth("P001", 0.95, "historical")
        assert r1 == r2


class TestCaseGenerator:
    def test_generates_300_plus_cases(self):
        cases = generate_all_cases()
        assert len(cases) >= 300

    def test_all_types_present(self):
        cases = generate_all_cases()
        types = {c["type"] for c in cases}
        assert types == {"var", "pnl", "execution", "risk"}

    def test_cases_have_expected_values(self):
        cases = generate_all_cases()
        for case in cases:
            assert "expected" in case
            assert isinstance(case["expected"], dict)
            assert len(case["expected"]) > 0

    def test_cases_have_expected_tools(self):
        cases = generate_all_cases()
        for case in cases:
            assert "expected_tools" in case
            assert len(case["expected_tools"]) > 0

    def test_deterministic_generation(self):
        cases1 = generate_all_cases(seed=42)
        cases2 = generate_all_cases(seed=42)
        assert len(cases1) == len(cases2)
        for c1, c2 in zip(cases1, cases2):
            assert c1["expected"] == c2["expected"]

    def test_max_per_type(self):
        cases = generate_all_cases(max_per_type=5)
        types = {}
        for c in cases:
            types[c["type"]] = types.get(c["type"], 0) + 1
        for count in types.values():
            assert count <= 5

    def test_save_generated_cases(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = Path(f.name)
        try:
            save_generated_cases(output_path=path, max_per_type=3)
            with open(path) as f:
                data = json.load(f)
            assert len(data) > 0
        finally:
            path.unlink(missing_ok=True)


class TestMetrics:
    def test_tool_selection_accuracy(self):
        results = [
            {"expected_tools": ["compute_var"], "tools_called": ["compute_var", "load_portfolio"]},
            {"expected_tools": ["compute_var"], "tools_called": ["compute_pnl"]},
        ]
        metrics = tool_selection_accuracy(results)
        assert metrics["accuracy"] == 0.5
        assert metrics["correct"] == 1
        assert metrics["total"] == 2

    def test_confidence_interval_all_pass(self):
        values = [True] * 100
        ci = confidence_interval(values)
        assert ci["mean"] == 1.0
        assert ci["ci_lower"] == 1.0
        assert ci["ci_upper"] == 1.0

    def test_confidence_interval_mixed(self):
        values = [True, True, True, False, True, True, False, True, True, True]
        ci = confidence_interval(values)
        assert 0.5 < ci["mean"] < 1.0
        assert ci["ci_lower"] <= ci["mean"]
        assert ci["ci_upper"] >= ci["mean"]

    def test_wilson_interval(self):
        result = wilson_interval(80, 100)
        assert 0.7 < result["ci_lower"] < 0.8
        assert 0.8 < result["ci_upper"] < 0.9

    def test_failure_analysis(self):
        results = [
            {"type": "var", "accurate": True, "case_id": "v1"},
            {"type": "var", "accurate": False, "case_id": "v2", "field_results": {"x": {"match": False}}},
            {"type": "pnl", "accurate": True, "case_id": "p1"},
        ]
        analysis = failure_analysis(results)
        assert analysis["total_failures"] == 1
        assert analysis["by_type"]["var"]["failures"] == 1
        assert analysis["by_type"]["pnl"]["failures"] == 0

    def test_regression_comparison(self):
        baseline = {"accuracy": 0.85, "grounding_rate": 1.0, "injection_catch_rate": 1.0}
        current = {"accuracy": 0.70, "grounding_rate": 0.98, "injection_catch_rate": 1.0}
        result = regression_comparison(baseline, current)
        assert result["has_regressions"]
        assert "accuracy" in result["regressed_metrics"]


class TestRegression:
    def test_save_and_load_baseline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            import eval.regression as reg
            original_dir = reg.BASELINE_DIR
            reg.BASELINE_DIR = Path(tmpdir)
            try:
                results = {
                    "accuracy": 0.87, "grounding_rate": 1.0,
                    "injection_catch_rate": 1.0, "total_cases": 30,
                    "accurate_cases": 26, "latency": {"total": {"p50": 2.1, "p95": 5.3}},
                    "case_results": [{"case_id": "v1", "accurate": True}],
                }
                save_baseline(results, "test_run")
                loaded = load_baseline("test_run")
                assert loaded is not None
                assert loaded["accuracy"] == 0.87
            finally:
                reg.BASELINE_DIR = original_dir

    def test_check_regression_no_baseline(self):
        import eval.regression as reg
        original_dir = reg.BASELINE_DIR
        reg.BASELINE_DIR = Path("/nonexistent")
        try:
            result = check_regression({"accuracy": 0.9})
            assert result["status"] == "no_baseline"
        finally:
            reg.BASELINE_DIR = original_dir
