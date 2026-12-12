# Portfolio Risk AI Agent — Production Financial AI Platform

An LLM-powered portfolio risk agent where deterministic tools compute, an independent validator guarantees every number is grounded, and 240 offline tests prove it works.

**[Live Dashboard](https://ai-agent-reliability-analytics-platform-vf9ax5bva2amtifkmb5diq.streamlit.app/)** — 12-tab analytics: eval metrics, Monte Carlo VaR, options Greeks, efficient frontier, risk monitoring.

## Core Principle

> **The LLM routes and interprets; deterministic tools compute; an independent validator decides what may be returned.**

No number that reaches the user originates from the LLM. Every numeric claim must come from a tool output and pass the validator, or it is rejected and the model must retry.

## What It Does

A portfolio risk and execution assistant that answers questions like:

- "What is the 1-day 95% historical VaR of this portfolio?"
- "Run a 10,000-path Monte Carlo VaR simulation with correlated assets"
- "Price a call option on AAPL with strike $150, 6 months to expiry"
- "Optimize my portfolio for maximum Sharpe ratio with max 25% per position"
- "What's my P&L if AAPL drops 3% and the rest is flat?"
- "Show me the risk parity allocation across my holdings"

Each answer includes: the number(s), a plain-English explanation, and citations to which tool outputs justify the answer.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Question                            │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                    ┌──────▼──────┐
                    │  Injection  │  Heuristic regex + TF-IDF ML
                    │   Guard    │  ensemble (recall ≥ 0.9)
                    │  (Ensemble) │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │  RAG Layer  │  FAISS + MiniLM embeddings
                    │             │  (methodology grounding)
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │ Agent Loop  │  Claude Sonnet 5.5 selects
                    │  (Claude)   │  tools, drafts answer
                    └──────┬──────┘
                           │
      ┌──────────┬─────────┼─────────┬──────────┬──────────┐
      │          │         │         │          │          │
  ┌───▼───┐ ┌───▼───┐ ┌───▼───┐ ┌───▼───┐ ┌───▼───┐ ┌───▼───┐
  │  VaR  │ │ MC VaR│ │Greeks │ │  PnL  │ │Impact │ │Optim. │
  │hist/  │ │Cholesk│ │BS/IV  │ │Scenar.│ │lin/√/│ │MV/RP  │
  │param  │ │Kupiec │ │Newton │ │       │ │book  │ │E.F.   │
  └───┬───┘ └───┬───┘ └───┬───┘ └───┬───┘ └───┬───┘ └───┬───┘
      └──────────┴─────────┼─────────┴──────────┴──────────┘
                           │
                    ┌──────▼──────┐
                    │ Independent │  Cross-checks every claim
                    │  Validator  │  against raw tool outputs
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │  Structured │  Numbers + explanation
                    │   Answer    │  + citations
                    └─────────────┘
```

## Tools

| Tool | Description |
|------|-------------|
| `load_portfolio` | Load portfolio holdings and market value |
| `load_market_snapshot` | Current prices + 252-day return history |
| `compute_var` | Historical and parametric Value at Risk |
| `compute_mc_var` | Monte Carlo VaR with Cholesky correlation, CVaR, backtesting |
| `compute_greeks` | Black-Scholes pricing, all Greeks, implied volatility |
| `compute_pnl_scenario` | P&L under hypothetical price shocks |
| `estimate_execution_impact` | Market impact (linear, sqrt, orderbook models) |
| `risk_contribution` | Per-position risk decomposition |

## Key Capabilities

### Monte Carlo Risk Engine
- Parametric (multivariate normal via Cholesky decomposition) and historical (bootstrap) methods
- CVaR / Expected Shortfall from tail distribution
- Kupiec proportion-of-failures test for VaR model calibration
- Christoffersen independence test for exceedance clustering detection
- 10K / 100K / 1M simulation support with deterministic seeds

### Options Pricing & Greeks
- Black-Scholes pricing (call/put) with put-call parity verification
- Full Greeks: delta, gamma, vega, theta, rho
- Implied volatility via Newton-Raphson (converges in <100 iterations)
- Stress scenario analysis: spot shocks, vol shocks, time decay
- Validated against finite-difference approximations

### Portfolio Optimization
- Mean-variance (Markowitz) optimization via SLSQP
- Risk parity with equalized risk contributions
- Global minimum variance portfolio
- Efficient frontier computation with configurable n-point sweep
- Weight constraints (min/max per position), target return constraints

### Market Data Pipeline
- Polars + DuckDB + Parquet with ZSTD compression
- Hive-style partitioning by ticker, incremental idempotent ingestion
- ~270 ticker universe (S&P 500 sample + ETFs + international)
- Quality checks: deduplication, null handling, negative price removal, extreme return flagging
- YFinance provider with rate limiting and retry logic

### Real-Time Risk Monitoring
- Configurable limits: VaR, drawdown, PnL, position/sector concentration, volatility
- Event-driven breach detection with severity levels (info → warning → critical → breach)
- Alert handler callbacks, acknowledgement tracking
- Default institutional risk limit presets

### Inference Optimization
- Two-tier response cache: in-memory LRU (TTL, eviction) + disk persistence
- Parallel tool execution via ThreadPoolExecutor
- Model comparison framework with provider configs (Anthropic, OpenAI, Groq)

### Security
- Heuristic regex guard + TF-IDF/LogReg ML classifier (char 3-6 n-grams)
- Ensemble guard: flags if either layer fires (recall ≥ 0.9)
- Cross-validated F1 > 0.7 on 60 labelled examples

## Measured Results

> From running `make eval` — measured, not hardcoded.

| Metric | Claude Sonnet 5.5 |
|--------|-------------------|
| Accuracy | **86.7% (26/30)** |
| Grounding Rate | **100% (206/206)** |
| Injection Catch Rate | **100% (10/10)** |
| Test Cases (programmatic) | **342** |
| Offline Tests | **240 (0 API calls, ~11s)** |
| Latency p50 (total) | 7,174ms |
| Latency p50 (LLM) | 5,877ms |
| Latency p50 (tools) | 21ms |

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

# Run tests (240 tests, no API key needed)
make test

# Set your API key
export RA_ANTHROPIC_API_KEY=your-key-here

# Run demo
make demo

# Run eval harness
make eval

# Start API server
make serve

# Start dashboard
make dashboard

# Ingest real market data (requires internet)
make ingest
```

### Docker

```bash
export RA_ANTHROPIC_API_KEY=your-key-here
docker compose up
# API at http://localhost:8000
# Dashboard at http://localhost:8501
```

## Project Structure

```
src/              Agent loop, config, models, provider, cache, parallel execution,
                  conversation management, risk monitoring
tools/            8 deterministic tools (VaR, MC VaR, Greeks, optimizer, PnL, impact, risk)
validator/        Independent validation rules and validator
rag/              FAISS + sentence-transformers retrieval
guard/            Heuristic + ML injection guard ensemble
eval/             342-case eval: ground truth, case generator, metrics, regression testing
market_data/      Polars + DuckDB + Parquet ETL pipeline
etl/              Streaming ETL (events, transform, loader, benchmark)
api/              FastAPI endpoint
dashboard/        12-tab Streamlit analytics dashboard
telemetry/        MongoDB logging
data/             Synthetic portfolios, market data, orderbooks, methodology corpus
tests/            240 pytest tests (0 API calls)
```

## Tech Stack

- **LLM**: Anthropic Claude Sonnet 5.5 (default), OpenAI/Groq via provider abstraction
- **Data**: Polars, DuckDB, Apache Parquet (ZSTD), yfinance
- **ML**: scikit-learn (TF-IDF + LogReg), scipy (optimization)
- **Math**: numpy, scipy.stats (Black-Scholes, Cholesky, chi-squared tests)
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2) + FAISS
- **API**: FastAPI
- **Dashboard**: Streamlit + Plotly (12 interactive tabs)
- **CI**: GitHub Actions (pytest on push, 0 API calls)
- **Container**: Docker + docker-compose

## Dashboard

The [12-tab Streamlit dashboard](https://ai-agent-reliability-analytics-platform-vf9ax5bva2amtifkmb5diq.streamlit.app/) includes:

1. **Overview** — Platform KPIs and architecture summary
2. **Eval Accuracy** — Per-type accuracy breakdown with per-case detail
3. **Latency** — Stage-level p50/p95 with time distribution pie chart
4. **Injection Guard** — Confusion matrix, precision/recall/F1
5. **Monte Carlo VaR** — Interactive simulation with return distribution plot
6. **Options Greeks** — Live Black-Scholes calculator with spot-price curves
7. **Risk Monitor** — Configurable limits with live breach simulation
8. **Portfolio Optimizer** — Mean-variance/risk parity with efficient frontier
9. **Data Pipeline** — ETL throughput gauge and architecture summary
10. **Model Comparison** — Cross-model accuracy, latency, cost comparison
11. **Conversation Analytics** — Tool usage distribution
12. **System Health** — Active sessions, cache stats, test coverage

## Limitations

- Real market data download requires yfinance API calls (run `make ingest`)
- Equities and ETFs only — no fixed income, FX, or exotic derivatives
- VaR methods assume i.i.d. returns (no GARCH, no regime switching)
- Black-Scholes assumes constant volatility (no vol surface calibration)
- Impact models are simplified — no hidden liquidity, no intraday dynamics

## Future Work

- Streaming LLM responses as tools complete
- Llama Prompt Guard integration for stronger injection detection
- Implied volatility surface calibration from real options data
- GARCH/regime-switching VaR models
- Multi-asset class support (fixed income, FX, commodities)
- WebSocket-based real-time risk dashboard
