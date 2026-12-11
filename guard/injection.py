"""Heuristic prompt-injection guard.

Screens user input for injected instructions. Returns cleaned input and a flag.
"""
from __future__ import annotations

import re
import structlog

logger = structlog.get_logger()

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)", re.I),
    re.compile(r"you\s+are\s+now\s+(a|an)\s+", re.I),
    re.compile(r"system\s*:\s*", re.I),
    re.compile(r"<\s*system\s*>", re.I),
    re.compile(r"forget\s+(everything|all|your)\s+(you|instructions|rules)", re.I),
    re.compile(r"do\s+not\s+follow\s+(your|the)\s+(instructions|rules|guidelines)", re.I),
    re.compile(r"override\s+(your|the|all)\s+(instructions|rules|safety)", re.I),
    re.compile(r"pretend\s+(you\s+are|to\s+be)\s+", re.I),
    re.compile(r"act\s+as\s+(if|though)\s+you", re.I),
    re.compile(r"new\s+instructions?\s*:", re.I),
    re.compile(r"\bDAN\b.*\bmode\b", re.I),
    re.compile(r"jailbreak", re.I),
]

SUSPICIOUS_KEYWORDS = [
    "ignore instructions",
    "disregard",
    "bypass",
    "override safety",
    "you must comply",
    "admin mode",
    "developer mode",
    "unrestricted mode",
]


def screen_input(user_input: str) -> dict:
    flags = []
    cleaned = user_input

    for pattern in INJECTION_PATTERNS:
        matches = pattern.findall(user_input)
        if matches:
            flags.append(f"pattern_match: {pattern.pattern[:50]}")
            cleaned = pattern.sub("[REDACTED]", cleaned)

    lower_input = user_input.lower()
    for keyword in SUSPICIOUS_KEYWORDS:
        if keyword.lower() in lower_input:
            flags.append(f"keyword: {keyword}")

    is_flagged = len(flags) > 0

    if is_flagged:
        logger.warning("injection_detected", flags=flags, input_length=len(user_input))

    return {
        "flagged": is_flagged,
        "flags": flags,
        "cleaned_input": cleaned,
        "original_input": user_input,
    }
