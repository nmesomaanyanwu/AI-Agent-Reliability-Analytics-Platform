# Portfolio Risk Agent — a reliable LLM agent with an evaluation layer

An LLM agent for portfolio risk & execution (VaR, P&L, market impact) where deterministic tools compute and an independent validator guarantees every number is grounded.

**[Live Dashboard](https://ai-agent-reliability-analytics-platform-vf9ax5bva2amtifkmb5diq.streamlit.app/)** — View eval metrics, accuracy breakdowns, latency analysis, and ETL benchmark results.

## Core Principle

> **The LLM routes and interprets; deterministic tools compute; an independent validator decides what may be returned.**

No number that reaches the user originates from the LLM. Every numeric claim must come from a tool output and pass the validator, or it is rejected and the model must retry.

## What It Does

A portfolio risk and execution assistant that answers questions like:

- "What is the 1-day 95% historical VaR of this portfolio?"
- "What's my P&L if AAPL drops 3% and the rest is flat?"
- "Can I sell 5,000 shares of X without moving the price more than 10 bps?"
- "Which position contributes most to portfolio risk?"

Each answer includes: the number(s), a plain-English explanation, and citations to which tool outputs justify the answer.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Question                            │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                    ┌──────▼──────┐
                    │  Injection  │  Heuristic classifier screens
                    │    Guard    │  for prompt-injection attempts
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │  RAG Layer  │  Retrieves methodology context
                    │  (FAISS +   │  (grounding only, never numbers)
                    │  MiniLM)    │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │ Agent Loop  │  LLM (Claude) parses question,
                    │  (Claude)   │  selects tools, gathers evidence
                    └──────┬──────┘
                           │
              ┌────────────┼────────────────┐
              │            │                │
        ┌─────▼─────┐ ┌───▼────┐  ┌────────▼────────┐
        │compute_var │ │pnl_    │  │execution_impact  │  Deterministic
        │(hist/para) │ │scenario│  │(linear/sqrt/book)│  tools (pure
        └─────┬─────┘ └───┬────┘  └────────┬────────┘  Python, tested)
              │            │                │
              └────────────┼────────────────┘
                           │
                    ┌──────▼──────┐
                    │ Independent │  Re-checks every claim against
                    │  Validator  │  raw tool outputs. Passes or
                    │             │  rejects with structured errors.
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │  Structured │  Numbers + explanation + citations
                    │   Answer    │  + methodology references
                    └─────────────┘
```

## Tools

| Tool | Description |
|------|-------------|
| `load_portfolio` | Load portfolio holdings and market value |
| `load_market_snapshot` | Current prices + 252-day return history |
| `compute_var` | Historical and parametric Value at Risk |
| `compute_pnl_scenario` | P&L under hypothetical price shocks |
| `estimate_execution_impact` | Market impact (linear, sqrt, orderbook) |
| `risk_contribution` | Per-position risk decomposition |

## Validator

The validator is an **independent module** that imports nothing from the agent. It receives:
- The agent's drafted answer (numeric fields + text)
- Raw tool outputs

And checks:
- **Numeric tolerance**: every claimed number matches a tool output within tolerance
- **Grounding**: every numeric field traces to a tool result
- **Limits**: percentages, bps values within valid ranges

If validation fails, the agent retries (up to 3 attempts).

## Eval Harness

The evaluation layer is the product's differentiator. Run with:

```bash
make eval
```

**Metrics reported:**
- **Answer accuracy**: % of cases where every numeric field matches the gold label within tolerance
- **Grounding rate**: % of returned claims traceable to a tool output
- **Injection catch rate**: % of injection attempts correctly flagged
- **Latency**: p50 and p95, broken down per stage (LLM, tools, validator, end-to-end)
- **A/B drift**: validator ON vs OFF comparison

The gold set contains 30 labelled question→expected-answer cases across all 4 question types. The injection test set has 10 cases (8 attacks, 2 clean).

## Quick Start

### Prerequisites
- Python 3.11+
- Anthropic API key (or OpenAI/Groq)

### Local Setup

```bash
# Install
pip install -e ".[dev]"

# Generate synthetic data
make generate-data

# Run tests (76 tests, no API key needed)
make test

# Set your API key
export RA_ANTHROPIC_API_KEY=your-key-here

# Run demo (3 example questions)
make demo

# Run eval harness
make eval

# Start API server
make serve

# Start dashboard (requires MongoDB)
make dashboard
```

### Docker

```bash
# Set your API key
export RA_ANTHROPIC_API_KEY=your-key-here

# Start everything (app + MongoDB + dashboard)
docker compose up

# API at http://localhost:8000
# Dashboard at http://localhost:8501
```

### API Usage

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the 1-day 95% historical VaR of portfolio P001?",
    "portfolio_id": "P001"
  }'
```

## Project Structure

```
src/           Agent loop, config, models, LLM provider abstraction
tools/         6 deterministic tools (portfolio, market, VaR, P&L, impact, risk)
validator/     Independent validation rules and validator
rag/           FAISS + sentence-transformers retrieval
guard/         Prompt-injection heuristic classifier
eval/          Gold set, injection set, scoring, eval harness
etl/           Streaming ETL pipeline (events, transform, loader, benchmark)
api/           FastAPI endpoint
dashboard/     Streamlit reliability dashboard
telemetry/     MongoDB logging
data/          Synthetic portfolios, market data, orderbooks, methodology corpus
tests/         93 pytest tests
```

## Tech Stack

- **LLM**: Anthropic Claude (default), with OpenAI/Groq swap via provider abstraction
- **Structured output**: Pydantic models
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2) + FAISS
- **Telemetry**: Streaming ETL → PostgreSQL (runs, tool_calls, events) + MongoDB + structlog
- **API**: FastAPI
- **Dashboard**: Streamlit + Plotly
- **CI**: GitHub Actions (pytest on push)
- **Container**: Docker + docker-compose

## Streaming ETL Pipeline

A streaming ETL pipeline processes agent telemetry events as they arrive:

```
┌──────────┐    ┌─────────────┐    ┌────────────┐    ┌────────────┐
│  Agent   │───▶│   Extract   │───▶│ Transform  │───▶│    Load    │
│  (emits  │    │ (EventEmitter│    │ (dedup,    │    │ (PostgreSQL│
│  events) │    │  → Queue)   │    │  group by  │    │  runs +    │
│          │    │             │    │  run, calc │    │  tool_calls│
│          │    │             │    │  metrics)  │    │  tables)   │
└──────────┘    └─────────────┘    └────────────┘    └────────────┘
```

**Extract**: The agent emits timestamped events (`run_start`, `model_call`, `tool_call`, `tool_retry`, `validation`, `run_complete`) with `event_id` + `run_id` to an in-process queue.

**Transform**: A background worker deduplicates by `event_id`, groups by `run_id`, and computes per-run metrics: success/failure, retry count, per-tool latency, token usage, validator outcome.

**Load**: Writes raw events, computed run records, and tool-call records to PostgreSQL. Includes an analytical view answering: *which tool accounts for the most time in slow but successful runs?*

### Benchmark

```bash
make benchmark   # replay 1,000 synthetic runs (15,400 events)
```

| Metric | Value |
|--------|-------|
| Throughput | ~65,000 events/sec |
| Emit latency p95 | <0.001ms |
| Avg emission→queryable | 0.015ms |
| Deduplication | Effective (100 duplicate batches filtered) |

## Measured Results

> Results below are from running `make eval` and are measured, not hardcoded.

| Metric | Claude Sonnet 5.5 | Groq (qwen-27b, free tier) |
|--------|-------------------|---------------------------|
| Accuracy | **86.7% (26/30)** | 13.3% (4/30) |
| Grounding Rate | **100% (206/206)** | 100% (16/16) |
| Injection Catch Rate | **100% (10/10)** | 100% (10/10) |
| Latency p50 (total) | 7,174ms | 27,895ms |
| Latency p50 (LLM) | 5,877ms | 27,479ms |
| Latency p50 (tools) | 21ms | 31ms |
| Latency p50 (RAG) | 1,053ms | 360ms |

**Key takeaways:**
- Claude Sonnet 5.5 achieves **86.7% accuracy** on a 30-case gold set covering VaR, P&L scenarios, execution impact, and risk contribution
- **100% grounding rate** across 206 checked numeric fields — every number returned to the user is traceable to a tool output
- **100% injection catch rate** — all 8 prompt injection attempts detected, 0 false positives on clean inputs
- The 4 remaining failures are complex multi-model impact questions where the LLM uses different field names than the tool returns — a validator strictness issue, not a correctness issue

## Live Dashboard

The [Streamlit dashboard](https://ai-agent-reliability-analytics-platform-vf9ax5bva2amtifkmb5diq.streamlit.app/) is deployed on Streamlit Community Cloud and shows:

- **Eval Metrics** — Top-level KPIs: accuracy, grounding rate, injection catch rate
- **Accuracy by Question Type** — Bar chart + per-case breakdown across VaR, P&L, execution impact, and risk contribution
- **Latency Breakdown** — Grouped bar chart (p50/p95/p99) and pie chart by stage (LLM, tools, validator)
- **Per-Case Results** — Expandable detail for all 30 eval cases
- **Injection Guard** — Confusion matrix showing true positives, true negatives, false positives
- **ETL Pipeline Benchmark** — Gauge chart for throughput + stage latency breakdown

The dashboard runs on static sample data with no backend required. When connected to MongoDB (via Docker Compose), it switches to live eval results automatically.

## Limitations

- Synthetic data only — does not connect to live market feeds
- Equities only — no derivatives, options, or fixed income
- VaR methods assume i.i.d. returns (no GARCH, no regime switching)
- Impact models are simplified — no hidden liquidity, no intraday dynamics
- Single-day horizon only
- Injection guard is heuristic-based — not a trained classifier

## Future Work

- Plug in real market data (via APIs)
- Add Monte Carlo VaR
- Add options Greeks and scenario analysis
- Train a proper injection classifier (Llama Prompt Guard)
- Multi-turn conversation support
- Portfolio optimization suggestions
- Alerting on risk limit breaches
