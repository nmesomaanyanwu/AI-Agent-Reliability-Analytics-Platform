"""Structured telemetry logging: every agent run is recorded."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import structlog

from telemetry.mongo import insert_one

logger = structlog.get_logger()


def log_run(
    question: str,
    portfolio_id: str,
    tool_calls: list[dict],
    validator_verdict: dict,
    answer: dict | None,
    latencies: dict[str, float],
    error: str | None = None,
    config: dict | None = None,
) -> str | None:
    doc = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "portfolio_id": portfolio_id,
        "tool_calls": tool_calls,
        "validator_verdict": validator_verdict,
        "answer": answer,
        "latencies": latencies,
        "error": error,
        "config": config or {},
    }
    logger.info("agent_run", question=question[:80], passed=validator_verdict.get("passed"))
    return insert_one("runs", doc)


def log_eval_result(result: dict[str, Any]) -> str | None:
    doc = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **result,
    }
    return insert_one("eval_results", doc)


class Timer:
    def __init__(self) -> None:
        self.stages: dict[str, float] = {}
        self._start: float = 0

    def start(self, stage: str) -> None:
        self._start = time.perf_counter()
        self._current_stage = stage

    def stop(self) -> float:
        elapsed = time.perf_counter() - self._start
        self.stages[self._current_stage] = elapsed
        return elapsed

    @property
    def total(self) -> float:
        return sum(self.stages.values())
