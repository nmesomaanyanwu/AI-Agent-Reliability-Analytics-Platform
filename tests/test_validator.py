"""Tests for the independent validator."""
from __future__ import annotations

import pytest

from src.models import AgentAnswer, Citation, ValidatorVerdict
from validator.validator import validate_answer
from validator.rules import (
    numeric_within_tolerance,
    all_claims_grounded,
    limits_respected,
)


class TestNumericWithinTolerance:
    def test_exact_match(self):
        errors = numeric_within_tolerance(
            {"var_dollar": 100.0},
            [{"var_dollar": 100.0}],
        )
        assert len(errors) == 0

    def test_within_tolerance(self):
        errors = numeric_within_tolerance(
            {"var_dollar": 100.5},
            [{"var_dollar": 100.0}],
            tolerance=0.01,
        )
        assert len(errors) == 0

    def test_exceeds_tolerance(self):
        errors = numeric_within_tolerance(
            {"var_dollar": 110.0},
            [{"var_dollar": 100.0}],
            tolerance=0.01,
        )
        assert len(errors) == 1
        assert "exceeds tolerance" in errors[0].message

    def test_missing_field_with_value_match(self):
        errors = numeric_within_tolerance(
            {"nonexistent": 100.0},
            [{"var_dollar": 100.0}],
        )
        assert len(errors) == 0

    def test_missing_field_no_match(self):
        errors = numeric_within_tolerance(
            {"nonexistent": 999.0},
            [{"var_dollar": 100.0}],
        )
        assert len(errors) == 1
        assert "not found" in errors[0].message


class TestAllClaimsGrounded:
    def test_all_grounded(self):
        checked, grounded, errors = all_claims_grounded(
            {"var_dollar": 100.0},
            [{"var_dollar": 100.0}],
        )
        assert checked == 1
        assert grounded == 1
        assert len(errors) == 0

    def test_ungrounded_claim(self):
        checked, grounded, errors = all_claims_grounded(
            {"made_up": 999.0},
            [{"var_dollar": 100.0}],
        )
        assert checked == 1
        assert grounded == 0
        assert len(errors) == 1

    def test_approximate_match(self):
        checked, grounded, errors = all_claims_grounded(
            {"my_var": 100.5},
            [{"var_dollar": 100.5}],
        )
        assert grounded == 1


class TestLimitsRespected:
    def test_valid_percentage(self):
        errors = limits_respected({"var_pct": 2.5})
        assert len(errors) == 0

    def test_invalid_percentage(self):
        errors = limits_respected({"var_pct": 150.0})
        assert len(errors) == 1

    def test_valid_bps(self):
        errors = limits_respected({"impact_bps": 50.0})
        assert len(errors) == 0

    def test_invalid_bps(self):
        errors = limits_respected({"impact_bps": 20000.0})
        assert len(errors) == 1


class TestValidateAnswer:
    def test_valid_answer_passes(self):
        answer = AgentAnswer(
            question="test",
            answer_text="VaR is $100",
            numeric_fields={"var_dollar": 100.0},
            citations=[Citation(tool_name="compute_var", field="var_dollar", value=100.0)],
        )
        verdict = validate_answer(answer, [{"var_dollar": 100.0}])
        assert verdict.passed

    def test_ungrounded_answer_fails(self):
        answer = AgentAnswer(
            question="test",
            answer_text="VaR is $999",
            numeric_fields={"made_up_number": 999.0},
            citations=[],
        )
        verdict = validate_answer(answer, [{"var_dollar": 100.0}])
        assert not verdict.passed

    def test_empty_numeric_fields_passes(self):
        answer = AgentAnswer(
            question="test",
            answer_text="Here is some text",
            numeric_fields={},
        )
        verdict = validate_answer(answer, [])
        assert verdict.passed

    def test_tolerance_mismatch_fails(self):
        answer = AgentAnswer(
            question="test",
            answer_text="VaR is $200",
            numeric_fields={"var_dollar": 200.0},
            citations=[],
        )
        verdict = validate_answer(answer, [{"var_dollar": 100.0}], tolerance=0.01)
        assert not verdict.passed
