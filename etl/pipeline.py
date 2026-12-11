"""Streaming ETL pipeline: reads events from queue, transforms, loads to PostgreSQL."""
from __future__ import annotations

import queue
import threading
import time

import structlog

from etl.events import Event, EventEmitter
from etl.transform import TransformWorker, RunRecord
from etl import loader

logger = structlog.get_logger()


class Pipeline:
    """Streaming ETL pipeline that processes agent events as they arrive.

    Runs a background thread that pulls events from the emitter's queue,
    deduplicates and transforms them, and loads results to PostgreSQL.
    """

    def __init__(self, emitter: EventEmitter, load_to_pg: bool = True):
        self._emitter = emitter
        self._worker = TransformWorker()
        self._load_to_pg = load_to_pg
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._runs_processed: list[RunRecord] = []
        self._events_processed: int = 0
        self._lock = threading.Lock()

    @property
    def runs_processed(self) -> list[RunRecord]:
        with self._lock:
            return list(self._runs_processed)

    @property
    def events_processed(self) -> int:
        with self._lock:
            return self._events_processed

    def start(self) -> None:
        """Start the background processing thread."""
        if self._load_to_pg:
            loader.init_schema()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="etl-pipeline")
        self._thread.start()
        logger.info("pipeline_started")

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the pipeline to stop and wait for it to drain."""
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        logger.info("pipeline_stopped", events_processed=self._events_processed)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                event = self._emitter.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            self._process_event(event)

        # Drain remaining events after stop signal
        while True:
            try:
                event = self._emitter.queue.get_nowait()
            except queue.Empty:
                break
            self._process_event(event)

    def _process_event(self, event: Event) -> None:
        with self._lock:
            self._events_processed += 1

        if self._load_to_pg:
            loader.insert_event(event)

        run_record = self._worker.process_event(event)
        if run_record is not None:
            if self._load_to_pg:
                loader.insert_run(run_record)
            with self._lock:
                self._runs_processed.append(run_record)
            logger.info(
                "run_record_emitted",
                run_id=run_record.run_id,
                success=run_record.success,
                latency_ms=run_record.total_latency_ms,
            )


def create_pipeline(load_to_pg: bool = True) -> tuple[EventEmitter, Pipeline]:
    """Convenience: create a wired emitter + pipeline pair."""
    emitter = EventEmitter()
    pipeline = Pipeline(emitter, load_to_pg=load_to_pg)
    return emitter, pipeline
