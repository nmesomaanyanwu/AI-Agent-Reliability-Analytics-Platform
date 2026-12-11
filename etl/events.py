"""Extract layer: structured event emission for agent telemetry."""
from __future__ import annotations

import queue
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class EventType(str, Enum):
    RUN_START = "run_start"
    MODEL_CALL_START = "model_call_start"
    MODEL_CALL_END = "model_call_end"
    TOOL_CALL_START = "tool_call_start"
    TOOL_CALL_END = "tool_call_end"
    TOOL_RETRY = "tool_retry"
    VALIDATION_START = "validation_start"
    VALIDATION_END = "validation_end"
    RUN_COMPLETE = "run_complete"


@dataclass
class Event:
    event_id: str
    run_id: str
    event_type: EventType
    timestamp: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["event_type"] = self.event_type.value
        return d


class EventEmitter:
    """Emits timestamped telemetry events to an in-process queue for streaming consumption."""

    def __init__(self, event_queue: queue.Queue[Event] | None = None):
        self._queue: queue.Queue[Event] = event_queue or queue.Queue()
        self._run_id: str | None = None

    @property
    def queue(self) -> queue.Queue[Event]:
        return self._queue

    @property
    def run_id(self) -> str | None:
        return self._run_id

    def _emit(self, event_type: EventType, payload: dict[str, Any]) -> Event:
        event = Event(
            event_id=str(uuid.uuid4()),
            run_id=self._run_id or "unknown",
            event_type=event_type,
            timestamp=datetime.now(timezone.utc).isoformat(),
            payload=payload,
        )
        self._queue.put(event)
        return event

    def run_start(self, question: str, portfolio_id: str | None = None) -> str:
        self._run_id = str(uuid.uuid4())
        self._emit(EventType.RUN_START, {
            "question": question,
            "portfolio_id": portfolio_id,
        })
        return self._run_id

    def model_call_start(self, attempt: int) -> None:
        self._emit(EventType.MODEL_CALL_START, {"attempt": attempt})

    def model_call_end(
        self,
        attempt: int,
        tokens_in: int,
        tokens_out: int,
        latency_ms: float,
        stop_reason: str,
    ) -> None:
        self._emit(EventType.MODEL_CALL_END, {
            "attempt": attempt,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_ms": latency_ms,
            "stop_reason": stop_reason,
        })

    def tool_call_start(self, tool_name: str, input_params: dict[str, Any]) -> None:
        self._emit(EventType.TOOL_CALL_START, {
            "tool_name": tool_name,
            "input_params": input_params,
        })

    def tool_call_end(
        self, tool_name: str, latency_ms: float, success: bool, output_size: int,
    ) -> None:
        self._emit(EventType.TOOL_CALL_END, {
            "tool_name": tool_name,
            "latency_ms": latency_ms,
            "success": success,
            "output_size": output_size,
        })

    def tool_retry(self, tool_name: str, attempt: int, error: str) -> None:
        self._emit(EventType.TOOL_RETRY, {
            "tool_name": tool_name,
            "attempt": attempt,
            "error": error,
        })

    def validation_start(self, attempt: int) -> None:
        self._emit(EventType.VALIDATION_START, {"attempt": attempt})

    def validation_end(self, attempt: int, passed: bool, errors: list[str]) -> None:
        self._emit(EventType.VALIDATION_END, {
            "attempt": attempt,
            "passed": passed,
            "errors": errors,
        })

    def run_complete(
        self,
        success: bool,
        total_latency_ms: float,
        total_tokens: int,
        retry_count: int,
        error: str | None = None,
    ) -> None:
        self._emit(EventType.RUN_COMPLETE, {
            "success": success,
            "total_latency_ms": total_latency_ms,
            "total_tokens": total_tokens,
            "retry_count": retry_count,
            "error": error,
        })
        self._run_id = None
