"""Tests for the ETL pipeline: events, transform, pipeline, benchmark."""
import queue
import time
import uuid

import pytest

from etl.events import Event, EventType, EventEmitter
from etl.transform import TransformWorker, RunRecord, ToolCallRecord
from etl.pipeline import Pipeline, create_pipeline
from etl.benchmark import run_benchmark, _generate_synthetic_run


# ── EventEmitter ──

class TestEventEmitter:
    def test_run_start_sets_run_id(self):
        emitter = EventEmitter()
        run_id = emitter.run_start("test question", "P001")
        assert run_id is not None
        assert emitter.run_id == run_id

    def test_events_go_to_queue(self):
        emitter = EventEmitter()
        emitter.run_start("q", "P001")
        emitter.model_call_start(0)
        emitter.model_call_end(0, tokens_in=100, tokens_out=50, latency_ms=500.0, stop_reason="end_turn")
        assert emitter.queue.qsize() == 3

    def test_all_events_have_run_id(self):
        emitter = EventEmitter()
        run_id = emitter.run_start("q", "P001")
        emitter.tool_call_start("compute_var", {"portfolio_id": "P001"})
        emitter.tool_call_end("compute_var", latency_ms=15.0, success=True, output_size=200)
        emitter.validation_start(0)
        emitter.validation_end(0, passed=True, errors=[])
        emitter.run_complete(success=True, total_latency_ms=2000.0, total_tokens=500, retry_count=0)

        events = []
        while not emitter.queue.empty():
            events.append(emitter.queue.get_nowait())
        assert all(e.run_id == run_id for e in events)

    def test_run_complete_clears_run_id(self):
        emitter = EventEmitter()
        emitter.run_start("q", "P001")
        emitter.run_complete(success=True, total_latency_ms=100, total_tokens=0, retry_count=0)
        assert emitter.run_id is None

    def test_event_to_dict(self):
        event = Event(
            event_id="abc", run_id="run1",
            event_type=EventType.RUN_START,
            timestamp="2026-01-01T00:00:00Z",
            payload={"question": "test"},
        )
        d = event.to_dict()
        assert d["event_type"] == "run_start"
        assert d["payload"]["question"] == "test"

    def test_tool_retry_event(self):
        emitter = EventEmitter()
        emitter.run_start("q", "P001")
        emitter.tool_retry("compute_var", attempt=2, error="timeout")
        event = None
        while not emitter.queue.empty():
            event = emitter.queue.get_nowait()
        assert event.event_type == EventType.TOOL_RETRY
        assert event.payload["attempt"] == 2


# ── TransformWorker ──

class TestTransformWorker:
    def _make_run_events(self, run_id: str) -> list[Event]:
        return _generate_synthetic_run(run_id, num_tools=2)

    def test_processes_complete_run(self):
        worker = TransformWorker()
        events = self._make_run_events("run-1")
        result = None
        for event in events:
            r = worker.process_event(event)
            if r is not None:
                result = r
        assert result is not None
        assert isinstance(result, RunRecord)
        assert result.run_id == "run-1"
        assert result.success is True
        assert result.tool_calls_count == 2

    def test_deduplicates_events(self):
        worker = TransformWorker()
        events = self._make_run_events("run-2")
        duplicated = events + events  # send each event twice
        results = []
        for event in duplicated:
            r = worker.process_event(event)
            if r is not None:
                results.append(r)
        assert len(results) == 1

    def test_tracks_model_calls(self):
        worker = TransformWorker()
        events = self._make_run_events("run-3")
        result = None
        for event in events:
            r = worker.process_event(event)
            if r is not None:
                result = r
        assert result.model_calls == 2

    def test_accumulates_tokens(self):
        worker = TransformWorker()
        events = self._make_run_events("run-4")
        result = None
        for event in events:
            r = worker.process_event(event)
            if r is not None:
                result = r
        assert result.total_tokens == (500 + 200 + 800 + 300)

    def test_ignores_orphan_events(self):
        worker = TransformWorker()
        orphan = Event(
            event_id="orphan-1", run_id="nonexistent",
            event_type=EventType.TOOL_CALL_START,
            timestamp="2026-01-01T00:00:00Z",
            payload={"tool_name": "ghost"},
        )
        assert worker.process_event(orphan) is None

    def test_tool_call_records(self):
        worker = TransformWorker()
        events = self._make_run_events("run-5")
        result = None
        for event in events:
            r = worker.process_event(event)
            if r is not None:
                result = r
        assert len(result.tool_calls) == 2
        assert all(isinstance(tc, ToolCallRecord) for tc in result.tool_calls)
        assert all(tc.success for tc in result.tool_calls)


# ── Pipeline ──

class TestPipeline:
    def test_pipeline_processes_events(self):
        emitter, pipeline = create_pipeline(load_to_pg=False)
        pipeline.start()

        emitter.run_start("test question", "P001")
        emitter.model_call_start(0)
        emitter.model_call_end(0, tokens_in=100, tokens_out=50, latency_ms=500.0, stop_reason="end_turn")
        emitter.validation_start(0)
        emitter.validation_end(0, passed=True, errors=[])
        emitter.run_complete(success=True, total_latency_ms=600.0, total_tokens=150, retry_count=0)

        time.sleep(0.5)
        pipeline.stop()

        assert pipeline.events_processed >= 6
        assert len(pipeline.runs_processed) == 1
        assert pipeline.runs_processed[0].success is True

    def test_pipeline_handles_multiple_runs(self):
        emitter, pipeline = create_pipeline(load_to_pg=False)
        pipeline.start()

        for i in range(5):
            emitter.run_start(f"question {i}", "P001")
            emitter.model_call_start(0)
            emitter.model_call_end(0, tokens_in=100, tokens_out=50, latency_ms=100.0, stop_reason="end_turn")
            emitter.run_complete(success=True, total_latency_ms=200.0, total_tokens=150, retry_count=0)

        time.sleep(0.5)
        pipeline.stop()

        assert len(pipeline.runs_processed) == 5


# ── Benchmark ──

class TestBenchmark:
    def test_synthetic_run_generation(self):
        events = _generate_synthetic_run("test-run", num_tools=4)
        types = [e.event_type for e in events]
        assert types[0] == EventType.RUN_START
        assert types[-1] == EventType.RUN_COMPLETE
        assert types.count(EventType.TOOL_CALL_START) == 4

    def test_benchmark_runs(self):
        result = run_benchmark(num_runs=50, tools_per_run=2, load_to_pg=False)
        assert result["total_runs"] == 50
        assert result["runs_completed"] == 50
        assert result["events_per_sec"] > 0
        assert result["dedup_effective"] is True

    def test_benchmark_with_duplicates(self):
        result = run_benchmark(num_runs=100, load_to_pg=False, include_duplicates=True)
        assert result["duplicate_batches"] == 10
        assert result["runs_completed"] == 100  # dedup means only original runs complete
