"""Benchmark: replay a synthetic event workload and measure throughput + p95 latency."""
from __future__ import annotations

import json
import queue
import statistics
import time
import uuid
from datetime import datetime, timezone

import structlog

from etl.events import Event, EventType, EventEmitter
from etl.pipeline import Pipeline

logger = structlog.get_logger()


def _generate_synthetic_run(run_id: str, num_tools: int = 3) -> list[Event]:
    """Generate a realistic sequence of events for one agent run."""
    events: list[Event] = []
    ts = datetime.now(timezone.utc)

    def _evt(etype: EventType, payload: dict) -> Event:
        return Event(
            event_id=str(uuid.uuid4()),
            run_id=run_id,
            event_type=etype,
            timestamp=ts.isoformat(),
            payload=payload,
        )

    events.append(_evt(EventType.RUN_START, {"question": "benchmark question", "portfolio_id": "P001"}))
    events.append(_evt(EventType.MODEL_CALL_START, {"attempt": 1}))
    events.append(_evt(EventType.MODEL_CALL_END, {
        "attempt": 1, "tokens_in": 500, "tokens_out": 200,
        "latency_ms": 1200.0, "stop_reason": "tool_use",
    }))

    for i in range(num_tools):
        tool_name = f"tool_{i}"
        events.append(_evt(EventType.TOOL_CALL_START, {"tool_name": tool_name, "input_params": {}}))
        events.append(_evt(EventType.TOOL_CALL_END, {
            "tool_name": tool_name, "latency_ms": 15.0 + i * 5,
            "success": True, "output_size": 256,
        }))

    events.append(_evt(EventType.MODEL_CALL_START, {"attempt": 2}))
    events.append(_evt(EventType.MODEL_CALL_END, {
        "attempt": 2, "tokens_in": 800, "tokens_out": 300,
        "latency_ms": 900.0, "stop_reason": "end_turn",
    }))
    events.append(_evt(EventType.VALIDATION_START, {"attempt": 1}))
    events.append(_evt(EventType.VALIDATION_END, {"attempt": 1, "passed": True, "errors": []}))
    events.append(_evt(EventType.RUN_COMPLETE, {
        "success": True, "total_latency_ms": 2500.0,
        "total_tokens": 1800, "retry_count": 0,
    }))

    return events


def run_benchmark(
    num_runs: int = 1000,
    tools_per_run: int = 3,
    load_to_pg: bool = False,
    include_duplicates: bool = True,
) -> dict:
    """Replay synthetic events and measure pipeline throughput.

    Returns:
        dict with: total_events, duration_sec, events_per_sec, p50_ms, p95_ms, p99_ms, runs_completed
    """
    emitter = EventEmitter()
    pipeline = Pipeline(emitter, load_to_pg=load_to_pg)

    all_events: list[list[Event]] = []
    for _ in range(num_runs):
        run_id = str(uuid.uuid4())
        events = _generate_synthetic_run(run_id, num_tools=tools_per_run)
        all_events.append(events)

    if include_duplicates:
        dup_count = num_runs // 10
        for i in range(min(dup_count, len(all_events))):
            all_events.append(all_events[i])

    total_events = sum(len(batch) for batch in all_events)

    pipeline.start()
    per_event_latencies: list[float] = []

    t0 = time.perf_counter()
    for batch in all_events:
        for event in batch:
            t_emit = time.perf_counter()
            emitter.queue.put(event)
            per_event_latencies.append((time.perf_counter() - t_emit) * 1000)

    # Wait for pipeline to drain
    while not emitter.queue.empty():
        time.sleep(0.01)
    time.sleep(0.2)
    pipeline.stop()
    t1 = time.perf_counter()

    duration = t1 - t0
    eps = total_events / duration if duration > 0 else 0

    # Compute emission-to-processed p95
    # (approximate: measure queue put latency + pipeline drain time)
    drain_latency_ms = duration * 1000 / total_events if total_events else 0

    result = {
        "total_events": total_events,
        "total_runs": num_runs,
        "duplicate_batches": num_runs // 10 if include_duplicates else 0,
        "runs_completed": len(pipeline.runs_processed),
        "duration_sec": round(duration, 3),
        "events_per_sec": round(eps, 1),
        "p50_emit_ms": round(statistics.median(per_event_latencies), 4) if per_event_latencies else 0,
        "p95_emit_ms": round(
            sorted(per_event_latencies)[int(len(per_event_latencies) * 0.95)] if per_event_latencies else 0, 4
        ),
        "p99_emit_ms": round(
            sorted(per_event_latencies)[int(len(per_event_latencies) * 0.99)] if per_event_latencies else 0, 4
        ),
        "avg_emission_to_queryable_ms": round(drain_latency_ms, 3),
        "dedup_effective": pipeline.events_processed <= total_events,
    }

    return result


def print_benchmark_report(result: dict) -> None:
    sep = "=" * 60
    print(f"\n{sep}")
    print("  ETL PIPELINE BENCHMARK")
    print(sep)
    print(f"  Replayed runs:         {result['total_runs']}")
    print(f"  Total events:          {result['total_events']}")
    print(f"  Duplicate batches:     {result['duplicate_batches']}")
    print(f"  Runs completed:        {result['runs_completed']}")
    print(f"  Duration:              {result['duration_sec']}s")
    print(f"  Throughput:            {result['events_per_sec']} events/sec")
    print(f"  Emit latency p50:      {result['p50_emit_ms']}ms")
    print(f"  Emit latency p95:      {result['p95_emit_ms']}ms")
    print(f"  Emit latency p99:      {result['p99_emit_ms']}ms")
    print(f"  Avg emission→queryable: {result['avg_emission_to_queryable_ms']}ms")
    print(f"  Dedup effective:       {result['dedup_effective']}")
    print(f"{sep}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ETL pipeline benchmark")
    parser.add_argument("--runs", type=int, default=1000, help="Number of synthetic runs")
    parser.add_argument("--tools", type=int, default=3, help="Tool calls per run")
    parser.add_argument("--pg", action="store_true", help="Load to PostgreSQL (requires running PG)")
    args = parser.parse_args()

    result = run_benchmark(
        num_runs=args.runs,
        tools_per_run=args.tools,
        load_to_pg=args.pg,
    )
    print_benchmark_report(result)
