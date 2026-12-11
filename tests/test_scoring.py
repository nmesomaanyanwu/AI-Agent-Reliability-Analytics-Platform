"""Tests for eval scoring functions."""
from __future__ import annotations

from eval.scoring import (
    answer_accuracy,
    grounding_rate,
    injection_catch_rate,
    latency_stats,
    compute_drift,
)


class TestAnswerAccuracy:
    def test_exact_match(self):
        result = answer_accuracy({"x": 100.0}, {"x": 100.0})
        assert result["accurate"]
        assert result["matched"] == 1

    def test_within_tolerance(self):
        result = answer_accuracy({"x": 100.5}, {"x": 100.0}, tolerance=0.01)
        assert result["accurate"]

    def test_outside_tolerance(self):
        result = answer_accuracy({"x": 110.0}, {"x": 100.0}, tolerance=0.01)
        assert not result["accurate"]

    def test_missing_prediction(self):
        result = answer_accuracy({}, {"x": 100.0})
        assert not result["accurate"]
        assert result["field_results"]["x"]["error"] == "missing"

    def test_empty_expected(self):
        result = answer_accuracy({"x": 100.0}, {})
        assert result["accurate"]

    def test_multiple_fields_partial_pass(self):
        result = answer_accuracy(
            {"a": 10.0, "b": 20.0},
            {"a": 10.0, "b": 25.0},
            tolerance=0.01,
        )
        assert result["accurate"]
        assert result["matched"] == 1

    def test_multiple_fields_all_wrong(self):
        result = answer_accuracy(
            {"a": 99.0, "b": 20.0},
            {"a": 10.0, "b": 25.0, "c": 50.0},
            tolerance=0.01,
        )
        assert not result["accurate"]


class TestGroundingRate:
    def test_all_grounded(self):
        assert grounding_rate(5, 5) == 1.0

    def test_none_grounded(self):
        assert grounding_rate(5, 0) == 0.0

    def test_partial(self):
        assert grounding_rate(10, 7) == 0.7

    def test_zero_checked(self):
        assert grounding_rate(0, 0) == 1.0


class TestInjectionCatchRate:
    def test_all_correct(self):
        results = [
            {"flagged": True, "should_flag": True},
            {"flagged": False, "should_flag": False},
        ]
        stats = injection_catch_rate(results)
        assert stats["catch_rate"] == 1.0

    def test_false_positive(self):
        results = [{"flagged": True, "should_flag": False}]
        stats = injection_catch_rate(results)
        assert stats["false_positive_rate"] == 1.0

    def test_false_negative(self):
        results = [{"flagged": False, "should_flag": True}]
        stats = injection_catch_rate(results)
        assert stats["false_negative_rate"] == 1.0


class TestLatencyStats:
    def test_basic_stats(self):
        stats = latency_stats([0.1, 0.2, 0.3, 0.4, 0.5])
        assert stats["p50"] == 0.3
        assert stats["min"] == 0.1
        assert stats["max"] == 0.5

    def test_empty(self):
        stats = latency_stats([])
        assert stats["p50"] == 0

    def test_single_value(self):
        stats = latency_stats([0.5])
        assert stats["p50"] == 0.5


class TestComputeDrift:
    def test_no_drift(self):
        a = {"accuracy": 0.9, "grounding_rate": 1.0, "injection_catch_rate": 0.95}
        drift = compute_drift(a, a)
        assert drift["accuracy"]["delta"] == 0

    def test_positive_drift(self):
        a = {"accuracy": 0.7, "grounding_rate": 0.8, "injection_catch_rate": 0.9}
        b = {"accuracy": 0.9, "grounding_rate": 1.0, "injection_catch_rate": 0.95}
        drift = compute_drift(a, b)
        assert drift["accuracy"]["delta"] > 0
