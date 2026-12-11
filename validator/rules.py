"""Validation rules — each takes an answer and tool outputs, returns errors."""
from __future__ import annotations

from typing import Any

from src.models import ValidationError


def numeric_within_tolerance(
    numeric_fields: dict[str, float],
    tool_outputs: list[dict[str, Any]],
    tolerance: float = 0.01,
) -> list[ValidationError]:
    errors = []
    tool_values = _extract_all_numeric_values(tool_outputs)

    for field_name, claimed_value in numeric_fields.items():
        matched_key = field_name if field_name in tool_values else None
        if matched_key is None:
            matched_key = _find_approximate_match(claimed_value, tool_values, tolerance)
        if matched_key is None:
            errors.append(ValidationError(
                rule="numeric_within_tolerance",
                message=f"Numeric field '{field_name}' not found in any tool output",
                field=field_name,
            ))
            continue

        expected = tool_values[matched_key]
        if expected == 0:
            if abs(claimed_value) > tolerance:
                errors.append(ValidationError(
                    rule="numeric_within_tolerance",
                    message=(
                        f"Field '{field_name}': claimed {claimed_value}, "
                        f"tool output {expected}, exceeds tolerance {tolerance}"
                    ),
                    field=field_name,
                ))
        else:
            rel_error = abs(claimed_value - expected) / abs(expected)
            if rel_error > tolerance:
                errors.append(ValidationError(
                    rule="numeric_within_tolerance",
                    message=(
                        f"Field '{field_name}': claimed {claimed_value}, "
                        f"tool output {expected}, relative error {rel_error:.4f} "
                        f"exceeds tolerance {tolerance}"
                    ),
                    field=field_name,
                ))
    return errors


def all_claims_grounded(
    numeric_fields: dict[str, float],
    tool_outputs: list[dict[str, Any]],
) -> tuple[int, int, list[ValidationError]]:
    """Returns (checked_count, grounded_count, errors)."""
    tool_values = _extract_all_numeric_values(tool_outputs)
    checked = len(numeric_fields)
    grounded = 0
    errors = []

    for field_name, claimed_value in numeric_fields.items():
        if field_name in tool_values:
            grounded += 1
        else:
            found_approx = _find_approximate_match(claimed_value, tool_values)
            if found_approx:
                grounded += 1
            else:
                errors.append(ValidationError(
                    rule="grounding",
                    message=f"Claim '{field_name}={claimed_value}' has no grounding in tool outputs",
                    field=field_name,
                ))

    return checked, grounded, errors


def limits_respected(
    numeric_fields: dict[str, float],
) -> list[ValidationError]:
    errors = []
    for field_name, value in numeric_fields.items():
        if "pct" in field_name or "rate" in field_name or "ratio" in field_name:
            if value < -100 or value > 100:
                errors.append(ValidationError(
                    rule="limits",
                    message=f"Field '{field_name}' value {value} outside [-100, 100] range",
                    field=field_name,
                ))
        if "bps" in field_name:
            if value < -10000 or value > 10000:
                errors.append(ValidationError(
                    rule="limits",
                    message=f"Field '{field_name}' value {value} outside [-10000, 10000] bps range",
                    field=field_name,
                ))
    return errors


def _extract_all_numeric_values(tool_outputs: list[dict[str, Any]]) -> dict[str, float]:
    values: dict[str, float] = {}
    for output in tool_outputs:
        _flatten_dict(output, "", values)
    return values


def _flatten_dict(d: dict | list | Any, prefix: str, result: dict[str, float]) -> None:
    if isinstance(d, dict):
        for key, val in d.items():
            new_key = f"{prefix}.{key}" if prefix else key
            _flatten_dict(val, new_key, result)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                result[key] = float(val)
                if prefix:
                    result[new_key] = float(val)
    elif isinstance(d, list):
        for i, item in enumerate(d):
            _flatten_dict(item, f"{prefix}[{i}]", result)


def _find_approximate_match(
    value: float, tool_values: dict[str, float], tolerance: float = 0.01
) -> str | None:
    for key, tv in tool_values.items():
        if tv == 0:
            if abs(value) < tolerance:
                return key
        elif abs(value - tv) / abs(tv) < tolerance:
            return key
    return None
