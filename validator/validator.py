"""Independent validator: checks agent answers against raw tool outputs.

This module deliberately imports NOTHING from src.agent — it receives the
drafted answer and tool outputs as plain data and validates independently.
"""
from __future__ import annotations

from typing import Any

from src.models import AgentAnswer, ValidatorVerdict

from validator.rules import (
    all_claims_grounded,
    limits_respected,
    numeric_within_tolerance,
)


def validate_answer(
    answer: AgentAnswer,
    tool_outputs: list[dict[str, Any]],
    tolerance: float = 0.01,
) -> ValidatorVerdict:
    all_errors = []
    warnings = []

    tolerance_errors = numeric_within_tolerance(
        answer.numeric_fields, tool_outputs, tolerance
    )
    all_errors.extend(tolerance_errors)

    checked, grounded, grounding_errors = all_claims_grounded(
        answer.numeric_fields, tool_outputs
    )
    all_errors.extend(grounding_errors)

    limit_errors = limits_respected(answer.numeric_fields)
    all_errors.extend(limit_errors)

    if not answer.citations:
        warnings.append("Answer has no citations linking numeric claims to tool outputs")

    if not answer.numeric_fields and answer.answer_text:
        warnings.append("Answer contains text but no structured numeric fields")

    return ValidatorVerdict(
        passed=len(all_errors) == 0,
        errors=all_errors,
        warnings=warnings,
        checked_fields=checked,
        grounded_fields=grounded,
    )
