# Interview Guide — Portfolio Risk AI Agent

30 technical questions and answers covering the platform's architecture, design decisions, and implementation details.

---

## Architecture & Design

**Q1: Walk me through the system architecture. How does a user query flow through the platform?**

User query enters the injection guard (heuristic regex + TF-IDF ML ensemble), then RAG retrieves methodology context from the FAISS index. The LLM selects which deterministic tools to call (VaR, PnL, Monte Carlo, Greeks, etc.), executes them, and drafts a structured answer citing tool outputs. An independent validator verifies every numeric claim is grounded in tool results before returning to the user. The key invariant: no number reaches the user from the LLM — every numeric claim comes from a deterministic tool and passes validation.

**Q2: Why did you choose an independent validator instead of relying on the LLM's output?**

LLMs hallucinate numbers. In financial applications, a hallucinated VaR or P&L figure could lead to real capital allocation errors. The validator module imports nothing from the agent — it receives raw tool outputs and the drafted answer, checks them independently. This separation of concerns means even if the LLM confabulates, the validator catches it before it reaches the user. We measured 100% grounding rate with the validator on vs. ~85% without.

**Q3: How does the tool registry work, and why is it important?**

`tools/registry.py` maps tool names to executor functions and JSON schemas for LLM tool-calling. Each tool has a strict input schema so the LLM knows what parameters are required. The registry currently has 8 tools (compute_var, compute_pnl, risk_contribution, estimate_execution_impact, compute_mc_var, compute_greeks, load_portfolio, load_market_snapshot). This decouples tool discovery from tool implementation — adding a new tool means adding a function and a schema entry.

**Q4: Explain the data loading abstraction. How does the platform switch between synthetic and real market data?**

`_get_data_loaders()` in the registry checks `settings.market_data_source`. When set to "auto", it tries the Parquet store first (via `market_data/bridge.py`) and falls back to synthetic CSV. This means the same agent tools work with both synthetic test data and real market data without code changes. The bridge layer lazy-loads the DuckDB pipeline and checks for Parquet file existence.

---

## Market Data Pipeline (Priority 1)

**Q5: Why Polars + DuckDB + Parquet instead of Pandas + SQLite + CSV?**

Three reasons: (1) Polars is 5-10x faster than Pandas for column operations on financial time series and uses Apache Arrow memory format natively. (2) DuckDB provides analytical SQL (window functions, aggregations) directly over Parquet files without loading everything into memory. (3) Parquet with ZSTD compression reduces storage by ~70% vs CSV while supporting predicate pushdown for selective reads. The pipeline handles 10M+ observation scale.

**Q6: Explain hive-style partitioning and why you chose to partition by ticker.**

Hive-style partitioning stores data as `ticker=AAPL/data.parquet`, `ticker=MSFT/data.parquet`, etc. Financial queries almost always filter by ticker first ("show me AAPL history"), so partitioning by ticker means DuckDB reads only the relevant partition files. This gives us partition pruning — a query for one ticker touches one file instead of scanning the entire dataset.

**Q7: How do you handle data quality issues in the ingestion pipeline?**

`market_data/quality.py` runs checks in sequence: (1) Deduplication by (date, ticker) using `unique(subset, keep="first")`. (2) Negative price removal — prices must be positive. (3) Extreme return flagging — daily returns beyond ±50% are flagged. (4) Null handling — forward-fill with explicit sorting by [ticker, date] before the fill to ensure deterministic behavior. The sorting was critical — without it, Polars' non-deterministic row ordering caused flaky tests.

**Q8: What was the pyarrow architecture mismatch issue and how did you solve it?**

The machine has arm64 architecture but pyarrow was compiled for x86_64. This caused `pl.from_pandas()` and DuckDB's `.pl()` to crash with `ImportError: incompatible architecture`. The fix: all DuckDB→Polars conversions use `fetchall()` + manual DataFrame construction from column descriptions, bypassing pyarrow entirely. This is a production pattern — you can't always control library binary compatibility.

---

## Eval Framework (Priority 2)

**Q9: How do you generate ground truth for 342 test cases without calling the LLM?**

Each test case type has a deterministic ground truth calculator that calls the same tool functions the agent would use. For VaR: `compute_var()` directly. For PnL: `compute_pnl_scenario()` and extract `result.pnl_pct`. For execution: `estimate_execution_impact()`. The case generator creates varied question phrasings programmatically (18 VaR, 115 PnL, 200 execution, 9 risk), and each case stores the expected values and expected tools.

**Q10: Explain bootstrap confidence intervals vs. Wilson score intervals.**

Bootstrap CI: resample the binary pass/fail results N times (default 1000), compute the statistic each time, take the 2.5th and 97.5th percentiles. Good for any metric but computationally heavier. Wilson score: closed-form CI for binary proportions that works better than the normal approximation at small sample sizes or extreme proportions (near 0% or 100%). We use Wilson for quick reporting and bootstrap when we need CIs on arbitrary metrics.

**Q11: How does regression testing work?**

`eval/regression.py` saves baseline results (accuracy per case, pass/fail status) as JSON. When a new eval run completes, `check_regression()` compares against the stored baseline to find (1) newly failing cases that previously passed, and (2) overall accuracy delta. This catches model regressions when upgrading Claude versions or changing prompts.

---

## Monte Carlo Risk Engine (Priority 3)

**Q12: Explain the two Monte Carlo methods and when you'd use each.**

Parametric: estimates mean and covariance from historical returns, then simulates from a multivariate normal using Cholesky decomposition of the covariance matrix. Assumes normal returns — works well for liquid equities over short horizons. Historical (bootstrap): resamples actual return vectors with replacement, preserving the empirical distribution including fat tails and skewness. Better for portfolios with options or during market stress when returns are non-normal.

**Q13: What is Cholesky decomposition and why is it needed here?**

Cholesky decomposes a positive-definite covariance matrix Σ into L·L^T where L is lower triangular. To simulate correlated returns: generate independent standard normal samples z, then compute L·z — the result has the target covariance structure. Without Cholesky, simulated asset returns would be independent, ignoring correlations (e.g., tech stocks moving together), which dramatically underestimates portfolio risk.

**Q14: Explain Kupiec's proportion-of-failures test.**

Kupiec tests whether the observed VaR exceedance rate matches the expected rate. If we have a 95% VaR, we expect ~5% exceedances. The test statistic is a likelihood ratio: LR = -2[log L(p_expected) - log L(p_observed)] where L is the binomial likelihood. Under H0, LR ~ chi-squared(1). If p-value < 0.05, the VaR model is miscalibrated. During implementation, I caught a bug where the formula used n instead of (n - x) in the log-likelihood, which made well-calibrated models fail the test.

**Q15: What does Christoffersen's independence test add beyond Kupiec?**

Kupiec tests only the unconditional coverage — are there the right number of exceedances? Christoffersen tests whether exceedances cluster. If VaR breaches happen on consecutive days, that signals a systematic problem even if the total count is correct. It uses a Markov chain transition matrix: P(breach today | breach yesterday) should equal P(breach today | no breach yesterday). Clustering means the conditional probabilities differ, suggesting the model underestimates persistent risk.

---

## Security (Priority 4)

**Q16: How does the ensemble injection guard work?**

Two layers: (1) Heuristic guard uses regex patterns for known injection phrases ("ignore previous instructions", "system prompt", "jailbreak", etc.) — fast, deterministic, low false-positive. (2) ML guard uses TF-IDF with character n-grams (3-6) feeding a logistic regression classifier trained on 60 labelled examples. The ensemble flags if either guard fires, achieving recall ≥ 0.9 — if the ML model misses a novel attack, the heuristic catches known patterns, and vice versa.

**Q17: Why character n-grams instead of word-level features?**

Character n-grams (like "igno", "nore", "ore_", "re_p") capture partial word matches, misspellings, and obfuscation attempts. An attacker who writes "1gnore prev1ous instruct1ons" defeats word-level tokenization but shares many character n-grams with the clean version. This makes the classifier more robust to evasion without needing a huge training set.

---

## Options Pricing (Priority 6)

**Q18: Explain Black-Scholes and its assumptions.**

Black-Scholes prices European options assuming: (1) log-normal stock price dynamics, (2) constant volatility, (3) no dividends, (4) continuous trading, (5) no transaction costs. The formula: C = S·N(d1) - K·e^(-rT)·N(d2). We validate with put-call parity (C - P = S - Ke^(-rT)) and finite-difference approximations of Greeks. In practice, we use it as a baseline — real markets have volatility smiles and term structure.

**Q19: How did you validate the Greeks implementation?**

Two methods: (1) Analytical bounds — delta for calls must be in (0,1), put delta in (-1,0), gamma and vega always positive, theta typically negative (time decay). (2) Finite-difference validation — delta should match (P(S+h) - P(S-h))/(2h) for small h, gamma should match the same applied to deltas. Our tests confirm agreement to within 10^-4 for delta and 10^-3 for gamma.

**Q20: How does Newton-Raphson implied volatility work?**

Given a market price, we find the volatility σ that makes Black-Scholes match. Starting from σ=0.3, iterate: σ_{n+1} = σ_n - (BS(σ_n) - market_price) / vega(σ_n). Vega is the derivative of price w.r.t. σ, making it the natural Newton-Raphson Jacobian. Convergence is typically under 10 iterations. We clamp σ to [0.001, 5.0] to prevent divergence and handle near-zero vega gracefully.

---

## Portfolio Optimization (Priority 9)

**Q21: Explain mean-variance optimization and its limitations.**

Markowitz mean-variance maximizes Sharpe ratio = (E[R] - Rf) / σ subject to weights summing to 1 and optional bounds. We use scipy's SLSQP solver. Limitations: (1) highly sensitive to expected return estimates — small changes flip the entire allocation. (2) Assumes returns are normally distributed. (3) Tends to produce concentrated portfolios. In practice, we offer risk parity as a more robust alternative.

**Q22: How does risk parity differ from mean-variance?**

Risk parity equalizes each asset's contribution to portfolio volatility, so no single asset dominates the risk budget. The objective minimizes Σ(w_i · (Σw)_i / σ_p - σ_p/n)^2. It doesn't need expected return estimates (the biggest source of estimation error), making it more robust. The tradeoff: it ignores return expectations entirely, so it won't concentrate on assets with higher Sharpe ratios.

---

## Risk Monitoring (Priority 8)

**Q23: How does the event-driven risk monitoring work?**

`RiskMonitor` holds a list of configurable limits (VaR, drawdown, concentration, volatility, etc.). Each `check()` call receives a `RiskSnapshot` and evaluates all enabled limits. Breaches generate `Alert` objects with severity levels and trigger registered handler callbacks. This is event-driven — the monitor doesn't poll; it reacts to snapshots pushed to it, enabling both real-time streaming and batch checking.

**Q24: What default risk limits does the platform provide?**

Seven limits covering: VaR 95% (5% warning), VaR 99% (8% critical), max drawdown (10% critical), daily loss (3% breach), position concentration (25% warning), sector concentration (40% warning), and volatility (30% warning). These are standard institutional risk limits. The severity levels (info → warning → critical → breach) map to different alerting channels in production.

---

## Infrastructure & Performance (Priority 5)

**Q25: How does the two-tier cache work?**

Layer 1: in-memory LRU with TTL — O(1) lookups, configurable max size with eviction, entries expire after TTL seconds. Layer 2: disk-backed JSON cache — survives process restarts. The `ResponseCache` checks memory first, then disk. Cache keys are deterministic SHA-256 hashes of (model, messages, tools) so identical queries hit the cache. This reduces API costs and latency for repeated questions.

**Q26: How does parallel tool execution work?**

`execute_tools_parallel()` uses `ThreadPoolExecutor` with `concurrent.futures`. When the LLM requests multiple independent tool calls (e.g., compute_var + compute_pnl for different portfolios), they run concurrently instead of sequentially. Each execution is wrapped with latency measurement. Tool calls that fail return error dictionaries instead of crashing the batch. Order is preserved via `enumerate` indexing.

---

## Testing & Quality

**Q27: How do you test without making API calls?**

All 240 tests run without any LLM API calls. Tool tests are pure Python — deterministic math functions. Agent tests mock the LLM provider to return predetermined tool calls and answers. Eval tests use the ground truth calculator that calls tools directly. Guard tests use the heuristic/ML classifiers which are self-contained. This means CI runs in ~11 seconds with zero API cost.

**Q28: What was the most subtle bug you found and how?**

The Kupiec test formula. The original had `n * log(1 - p_expected)` instead of `(n - x) * log(1 - p_expected)`. This made well-calibrated VaR models fail the test — the likelihood ratio was computed incorrectly. I found it because the "well-calibrated" test case was failing: a VaR model with exactly the expected exceedance rate should pass the Kupiec test. Tracing through the math revealed the formula error.

---

## Production Considerations

**Q29: How would you deploy this to production?**

The platform has Docker + docker-compose support. For production: (1) Real market data via yfinance with the pipeline doing incremental nightly ingestion. (2) PostgreSQL for conversation state, MongoDB for telemetry. (3) FastAPI behind a load balancer. (4) Streamlit dashboard on an internal network. (5) Risk monitoring with webhooks to Slack/PagerDuty for breach alerts. (6) CI/CD running the full 240-test suite + regression checks on every deploy.

**Q30: What would you improve if you had more time?**

(1) Streaming responses — the agent should stream partial answers as tools complete. (2) Llama Prompt Guard integration for stronger injection detection. (3) Real options market data for implied volatility surface calibration. (4) Backtesting the portfolio optimizer against historical data. (5) Multi-asset class support (fixed income, FX). (6) Model fine-tuning on financial Q&A for better tool selection accuracy. (7) Websocket-based real-time risk dashboard instead of polling.
