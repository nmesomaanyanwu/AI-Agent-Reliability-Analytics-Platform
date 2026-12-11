"""Transform layer: deduplicate, group by run, compute per-run metrics."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from etl.events import Event, EventType


@dataclass
class ToolCallRecord:
    run_id: str
    tool_name: str
    started_at: str
    completed_at: str | None = None
    latency_ms: float = 0.0
    success: bool = True
    retry_attempt: int = 0
    output_size: int = 0


@dataclass
class RunRecord:
    run_id: str
    question: str = ""
    portfolio_id: str | None = None
    started_at: str = ""
    completed_at: str | None = None
    success: bool = False
    retry_count: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    validator_passed: bool = False
    model_calls: int = 0
    tool_calls_count: int = 0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


@dataclass
class _RunState:
    """Mutable accumulator for events within a single run."""
    run_id: str
    question: str = ""
    portfolio_id: str | None = None
    started_at: str = ""
    model_calls: int = 0
    total_tokens: int = 0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    _pending_tool: ToolCallRecord | None = field(default=None, repr=False)
    validation_passed: bool = False
    retry_count: int = 0


class TransformWorker:
    """Processes raw events into RunRecord and ToolCallRecord objects.

    Deduplicates by event_id, groups by run_id, computes metrics on run_complete.
    """

    def __init__(self) -> None:
        self._seen_event_ids: set[str] = set()
        self._runs: dict[str, _RunState] = {}

    @property
    def seen_count(self) -> int:
        return len(self._seen_event_ids)

    def process_event(self, event: Event) -> RunRecord | None:
        """Process a single event. Returns a RunRecord when a run completes, else None."""
        if event.event_id in self._seen_event_ids:
            return None
        self._seen_event_ids.add(event.event_id)

        state = self._runs.get(event.run_id)

        if event.event_type == EventType.RUN_START:
            state = _RunState(
                run_id=event.run_id,
                question=event.payload.get("question", ""),
                portfolio_id=event.payload.get("portfolio_id"),
                started_at=event.timestamp,
            )
            self._runs[event.run_id] = state
            return None

        if state is None:
            return None

        handler = _HANDLERS.get(event.event_type)
        if handler:
            return handler(self, state, event)
        return None

    def _handle_model_call_start(self, state: _RunState, event: Event) -> None:
        state.model_calls += 1
        return None

    def _handle_model_call_end(self, state: _RunState, event: Event) -> None:
        p = event.payload
        state.total_tokens += p.get("tokens_in", 0) + p.get("tokens_out", 0)
        return None

    def _handle_tool_call_start(self, state: _RunState, event: Event) -> None:
        state._pending_tool = ToolCallRecord(
            run_id=event.run_id,
            tool_name=event.payload.get("tool_name", ""),
            started_at=event.timestamp,
        )
        return None

    def _handle_tool_call_end(self, state: _RunState, event: Event) -> None:
        p = event.payload
        rec = state._pending_tool or ToolCallRecord(
            run_id=event.run_id,
            tool_name=p.get("tool_name", ""),
            started_at=event.timestamp,
        )
        rec.completed_at = event.timestamp
        rec.latency_ms = p.get("latency_ms", 0.0)
        rec.success = p.get("success", True)
        rec.output_size = p.get("output_size", 0)
        state.tool_calls.append(rec)
        state._pending_tool = None
        return None

    def _handle_tool_retry(self, state: _RunState, event: Event) -> None:
        state.retry_count += 1
        return None

    def _handle_validation_end(self, state: _RunState, event: Event) -> None:
        if event.payload.get("passed", False):
            state.validation_passed = True
        return None

    def _handle_run_complete(self, state: _RunState, event: Event) -> RunRecord:
        p = event.payload
        record = RunRecord(
            run_id=state.run_id,
            question=state.question,
            portfolio_id=state.portfolio_id,
            started_at=state.started_at,
            completed_at=event.timestamp,
            success=p.get("success", False),
            retry_count=p.get("retry_count", state.retry_count),
            total_tokens=p.get("total_tokens", state.total_tokens),
            total_latency_ms=p.get("total_latency_ms", 0.0),
            validator_passed=state.validation_passed,
            model_calls=state.model_calls,
            tool_calls_count=len(state.tool_calls),
            tool_calls=list(state.tool_calls),
        )
        del self._runs[state.run_id]
        return record


_HANDLERS: dict = {
    EventType.MODEL_CALL_START: TransformWorker._handle_model_call_start,
    EventType.MODEL_CALL_END: TransformWorker._handle_model_call_end,
    EventType.TOOL_CALL_START: TransformWorker._handle_tool_call_start,
    EventType.TOOL_CALL_END: TransformWorker._handle_tool_call_end,
    EventType.TOOL_RETRY: TransformWorker._handle_tool_retry,
    EventType.VALIDATION_START: lambda self, state, event: None,
    EventType.VALIDATION_END: TransformWorker._handle_validation_end,
    EventType.RUN_COMPLETE: TransformWorker._handle_run_complete,
}
