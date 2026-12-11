"""Load layer: write raw events, run records, and tool-call records to PostgreSQL."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import structlog

from src.config import settings
from etl.events import Event
from etl.transform import RunRecord, ToolCallRecord

logger = structlog.get_logger()

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def _get_connection():
    import psycopg2
    return psycopg2.connect(settings.postgres_dsn)


def init_schema() -> None:
    """Create tables if they don't exist."""
    sql = _SCHEMA_PATH.read_text()
    try:
        conn = _get_connection()
        with conn:
            with conn.cursor() as cur:
                cur.execute(sql)
        conn.close()
        logger.info("pg_schema_initialized")
    except Exception as e:
        logger.warning("pg_schema_init_failed", error=str(e))


def insert_event(event: Event) -> None:
    """Insert a raw event into the events table."""
    try:
        conn = _get_connection()
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO events (event_id, run_id, event_type, timestamp, payload)
                       VALUES (%s, %s, %s, %s, %s)
                       ON CONFLICT (event_id) DO NOTHING""",
                    (
                        event.event_id,
                        event.run_id,
                        event.event_type.value if hasattr(event.event_type, "value") else event.event_type,
                        event.timestamp,
                        json.dumps(event.payload),
                    ),
                )
        conn.close()
    except Exception as e:
        logger.warning("pg_insert_event_failed", error=str(e))


def insert_run(record: RunRecord) -> None:
    """Insert a computed run record and its tool calls."""
    try:
        conn = _get_connection()
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO runs
                       (run_id, question, portfolio_id, started_at, completed_at,
                        success, retry_count, total_tokens, total_latency_ms,
                        validator_passed, model_calls, tool_calls_count)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (run_id) DO UPDATE SET
                        completed_at = EXCLUDED.completed_at,
                        success = EXCLUDED.success,
                        retry_count = EXCLUDED.retry_count,
                        total_tokens = EXCLUDED.total_tokens,
                        total_latency_ms = EXCLUDED.total_latency_ms,
                        validator_passed = EXCLUDED.validator_passed,
                        model_calls = EXCLUDED.model_calls,
                        tool_calls_count = EXCLUDED.tool_calls_count""",
                    (
                        record.run_id,
                        record.question,
                        record.portfolio_id,
                        record.started_at,
                        record.completed_at,
                        record.success,
                        record.retry_count,
                        record.total_tokens,
                        record.total_latency_ms,
                        record.validator_passed,
                        record.model_calls,
                        record.tool_calls_count,
                    ),
                )
                for tc in record.tool_calls:
                    _insert_tool_call(cur, tc)
        conn.close()
        logger.info("pg_run_inserted", run_id=record.run_id)
    except Exception as e:
        logger.warning("pg_insert_run_failed", error=str(e))


def _insert_tool_call(cur: Any, tc: ToolCallRecord) -> None:
    cur.execute(
        """INSERT INTO tool_calls
           (run_id, tool_name, started_at, completed_at, latency_ms,
            success, retry_attempt, output_size)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
        (
            tc.run_id,
            tc.tool_name,
            tc.started_at,
            tc.completed_at,
            tc.latency_ms,
            tc.success,
            tc.retry_attempt,
            tc.output_size,
        ),
    )


def query_slow_successful_tools() -> list[dict]:
    """Run the analytical query: which tool accounts for the most time in slow successful runs."""
    try:
        conn = _get_connection()
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM slow_successful_tool_breakdown")
            cols = [desc[0] for desc in cur.description]
            rows = [dict(zip(cols, row)) for row in cur.fetchall()]
        conn.close()
        return rows
    except Exception as e:
        logger.warning("pg_query_failed", error=str(e))
        return []
