CREATE TABLE IF NOT EXISTS events (
    event_id    TEXT PRIMARY KEY,
    run_id      TEXT NOT NULL,
    event_type  TEXT NOT NULL,
    timestamp   TIMESTAMPTZ NOT NULL,
    payload     JSONB NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_events_run_id ON events (run_id);
CREATE INDEX IF NOT EXISTS idx_events_type   ON events (event_type);

CREATE TABLE IF NOT EXISTS runs (
    run_id              TEXT PRIMARY KEY,
    question            TEXT NOT NULL DEFAULT '',
    portfolio_id        TEXT,
    started_at          TIMESTAMPTZ NOT NULL,
    completed_at        TIMESTAMPTZ,
    success             BOOLEAN NOT NULL DEFAULT FALSE,
    retry_count         INTEGER NOT NULL DEFAULT 0,
    total_tokens        INTEGER NOT NULL DEFAULT 0,
    total_latency_ms    REAL NOT NULL DEFAULT 0,
    validator_passed    BOOLEAN NOT NULL DEFAULT FALSE,
    model_calls         INTEGER NOT NULL DEFAULT 0,
    tool_calls_count    INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_runs_success ON runs (success);

CREATE TABLE IF NOT EXISTS tool_calls (
    id              SERIAL PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES runs(run_id),
    tool_name       TEXT NOT NULL,
    started_at      TIMESTAMPTZ NOT NULL,
    completed_at    TIMESTAMPTZ,
    latency_ms      REAL NOT NULL DEFAULT 0,
    success         BOOLEAN NOT NULL DEFAULT TRUE,
    retry_attempt   INTEGER NOT NULL DEFAULT 0,
    output_size     INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_tool_calls_run_id   ON tool_calls (run_id);
CREATE INDEX IF NOT EXISTS idx_tool_calls_name     ON tool_calls (tool_name);

-- Analytical view: which tool accounts for the most time in slow but successful runs?
CREATE OR REPLACE VIEW slow_successful_tool_breakdown AS
WITH slow_threshold AS (
    SELECT percentile_cont(0.75) WITHIN GROUP (ORDER BY total_latency_ms) AS p75
    FROM runs
    WHERE success = TRUE
)
SELECT
    tc.tool_name,
    COUNT(*)                              AS call_count,
    ROUND(AVG(tc.latency_ms)::numeric, 1)   AS avg_latency_ms,
    ROUND(SUM(tc.latency_ms)::numeric, 1)   AS total_time_ms,
    ROUND(
        (SUM(tc.latency_ms) / NULLIF(SUM(SUM(tc.latency_ms)) OVER (), 0) * 100)::numeric,
        1
    ) AS pct_of_total_tool_time
FROM tool_calls tc
JOIN runs r ON tc.run_id = r.run_id
CROSS JOIN slow_threshold st
WHERE r.success = TRUE
  AND r.total_latency_ms > st.p75
GROUP BY tc.tool_name
ORDER BY total_time_ms DESC;
