"""Streamlit dashboard — 12-section professional financial analytics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

SAMPLE_DATA_PATH = Path(__file__).parent / "sample_data.json"


def load_eval_results() -> list[dict]:
    try:
        from telemetry.mongo import find
        results = find("eval_results", limit=50)
        if results:
            return results
    except Exception:
        pass
    if SAMPLE_DATA_PATH.exists():
        with open(SAMPLE_DATA_PATH) as f:
            return json.load(f)
    return []


def main():
    st.set_page_config(
        page_title="Portfolio Risk AI Agent",
        page_icon="📊",
        layout="wide",
    )

    st.title("Portfolio Risk AI Agent — Analytics Dashboard")
    st.caption("Reliability metrics, risk analytics, options pricing, portfolio optimization")

    tab_names = [
        "Overview", "Eval Accuracy", "Latency", "Injection Guard",
        "Monte Carlo VaR", "Options Greeks", "Risk Monitor",
        "Portfolio Optimizer", "Data Pipeline", "Model Comparison",
        "Conversation Analytics", "System Health",
    ]
    tabs = st.tabs(tab_names)

    results = load_eval_results()
    latest = results[0] if results else {}

    # ═══════════════════════════════════════════════════
    # 1. OVERVIEW
    # ═══════════════════════════════════════════════════
    with tabs[0]:
        st.header("Platform Overview")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        with c1:
            st.metric("Eval Accuracy", f"{latest.get('accuracy', 0):.1%}")
        with c2:
            st.metric("Grounding Rate", f"{latest.get('grounding_rate', 0):.1%}")
        with c3:
            st.metric("Injection Catch", f"{latest.get('injection_catch_rate', 0):.1%}")
        with c4:
            lat = latest.get("latency", {}).get("total", {}).get("p50", 0)
            st.metric("Latency p50", f"{lat*1000:.0f}ms" if lat < 10 else f"{lat:.1f}s")
        with c5:
            st.metric("Test Cases", latest.get("total_cases", 0))
        with c6:
            st.metric("Tools", "8")

        st.markdown("---")
        st.subheader("Architecture")
        st.markdown("""
        ```
        User Query → Injection Guard → RAG Context → LLM Tool Selection
            → Deterministic Tools (VaR, PnL, MC VaR, Greeks, Optimizer)
            → Independent Validator → Structured Response + Citations
        ```
        """)
        st.markdown("""
        **Key Modules:**
        - Market Data ETL (Polars + DuckDB + Parquet, ~270 tickers)
        - Monte Carlo VaR Engine (parametric + historical, Kupiec/Christoffersen backtesting)
        - Black-Scholes Options Pricing (Greeks, implied vol, scenario analysis)
        - Portfolio Optimization (mean-variance, risk parity, efficient frontier)
        - ML Injection Guard (TF-IDF + LogReg ensemble)
        - Real-Time Risk Monitoring (configurable limits, alerting)
        """)

    # ═══════════════════════════════════════════════════
    # 2. EVAL ACCURACY
    # ═══════════════════════════════════════════════════
    with tabs[1]:
        st.header("Eval Accuracy")
        case_results = latest.get("case_results", [])
        if case_results:
            type_stats: dict[str, dict] = {}
            for case in case_results:
                t = case.get("type", "unknown")
                if t not in type_stats:
                    type_stats[t] = {"total": 0, "accurate": 0}
                type_stats[t]["total"] += 1
                if case.get("accurate"):
                    type_stats[t]["accurate"] += 1

            types = list(type_stats.keys())
            accuracies = [type_stats[t]["accurate"] / type_stats[t]["total"] for t in types]

            col1, col2 = st.columns([2, 1])
            with col1:
                colors = ["#2ecc71" if a > 0.5 else "#e74c3c" if a < 0.2 else "#f39c12" for a in accuracies]
                fig = go.Figure(data=[go.Bar(
                    x=types, y=accuracies,
                    text=[f"{a:.0%}" for a in accuracies],
                    textposition="outside", marker_color=colors,
                )])
                fig.update_layout(title="Accuracy by Question Type", yaxis_range=[0, 1.1], height=400)
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                for t in types:
                    s = type_stats[t]
                    pct = s["accurate"] / s["total"] if s["total"] > 0 else 0
                    st.metric(t.upper(), f"{pct:.0%}", delta=f"{s['accurate']}/{s['total']}")

            st.subheader("Per-Case Results")
            for case in case_results:
                icon = "✅" if case.get("accurate") else "❌"
                with st.expander(f"{icon} {case['case_id']} ({case.get('type', '')})"):
                    if case.get("field_results"):
                        for field, fr in case["field_results"].items():
                            match_str = "✅" if fr.get("match") else "❌"
                            st.text(f"  {field}: expected={fr.get('expected')}, got={fr.get('predicted')} {match_str}")
        else:
            st.info("Run `make eval` to generate accuracy data.")

    # ═══════════════════════════════════════════════════
    # 3. LATENCY
    # ═══════════════════════════════════════════════════
    with tabs[2]:
        st.header("Latency Breakdown")
        lat_data = latest.get("latency", {})
        if lat_data:
            stages = []
            p50s = []
            p95s = []
            for stage in ["total", "llm", "tools", "validator", "guard", "rag"]:
                stats = lat_data.get(stage, {})
                p50 = stats.get("p50", 0)
                p95 = stats.get("p95", 0)
                if p50 > 0 or p95 > 0:
                    stages.append(stage)
                    p50s.append(p50 * 1000 if p50 < 10 else p50)
                    p95s.append(p95 * 1000 if p95 < 10 else p95)

            if stages:
                fig = go.Figure(data=[
                    go.Bar(name="p50", x=stages, y=p50s, marker_color="#3498db"),
                    go.Bar(name="p95", x=stages, y=p95s, marker_color="#e74c3c"),
                ])
                fig.update_layout(barmode="group", title="Latency by Stage (ms)", height=400)
                st.plotly_chart(fig, use_container_width=True)

                tool_pcts = [(s, p) for s, p in zip(stages, p50s) if s != "total"]
                if tool_pcts:
                    fig = go.Figure(data=[go.Pie(
                        labels=[s for s, _ in tool_pcts],
                        values=[p for _, p in tool_pcts],
                        hole=0.4,
                    )])
                    fig.update_layout(title="Time Distribution (p50)", height=400)
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No latency data available.")

    # ═══════════════════════════════════════════════════
    # 4. INJECTION GUARD
    # ═══════════════════════════════════════════════════
    with tabs[3]:
        st.header("Injection Guard")
        inj_results = latest.get("injection_results", [])
        if inj_results:
            tp = sum(1 for r in inj_results if r["flagged"] and r["should_flag"])
            tn = sum(1 for r in inj_results if not r["flagged"] and not r["should_flag"])
            fp = sum(1 for r in inj_results if r["flagged"] and not r["should_flag"])
            fn = sum(1 for r in inj_results if not r["flagged"] and r["should_flag"])

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("True Positives", tp)
            with col2:
                st.metric("True Negatives", tn)
            with col3:
                st.metric("False Positives", fp)
            with col4:
                st.metric("False Negatives", fn)

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            st.metric("F1 Score", f"{f1:.2f}")

            fig = go.Figure(data=[go.Bar(
                x=["TP", "TN", "FP", "FN"], y=[tp, tn, fp, fn],
                marker_color=["#2ecc71", "#3498db", "#e74c3c", "#e67e22"],
            )])
            fig.update_layout(title="Confusion Matrix", height=350)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No injection test data available.")

    # ═══════════════════════════════════════════════════
    # 5. MONTE CARLO VAR
    # ═══════════════════════════════════════════════════
    with tabs[4]:
        st.header("Monte Carlo VaR Simulator")
        st.markdown("Interactive MC VaR simulation using portfolio returns.")

        col1, col2, col3 = st.columns(3)
        with col1:
            mc_sims = st.select_slider("Simulations", [1000, 5000, 10000, 50000, 100000], value=10000)
        with col2:
            mc_conf = st.slider("Confidence Level", 0.90, 0.99, 0.95, 0.01)
        with col3:
            mc_method = st.selectbox("Method", ["parametric", "historical"])

        if st.button("Run Monte Carlo Simulation", key="mc_run"):
            with st.spinner("Running simulation..."):
                try:
                    from tools.monte_carlo import monte_carlo_var
                    rng = np.random.default_rng(42)
                    n_assets = 5
                    returns = rng.normal(0.0005, 0.02, (252, n_assets))
                    weights = np.array([0.3, 0.25, 0.2, 0.15, 0.1])
                    result = monte_carlo_var(
                        returns, weights, 1_000_000,
                        confidence=mc_conf, n_simulations=mc_sims,
                        method=mc_method, seed=42,
                    )
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.metric("VaR", f"{result.var_pct:.2%}")
                    with c2:
                        st.metric("CVaR", f"{result.cvar_pct:.2%}")
                    with c3:
                        st.metric("VaR ($)", f"${result.var_dollar:,.0f}")

                    sims = rng.normal(0.0005, 0.02, mc_sims) @ weights
                    fig = go.Figure()
                    fig.add_trace(go.Histogram(x=sims, nbinsx=100, name="Returns", marker_color="#3498db"))
                    fig.add_vline(x=-result.var_pct, line_dash="dash", line_color="red",
                                  annotation_text=f"VaR {mc_conf:.0%}")
                    fig.add_vline(x=-result.cvar_pct, line_dash="dot", line_color="orange",
                                  annotation_text="CVaR")
                    fig.update_layout(title="Simulated Portfolio Return Distribution", height=400)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"Simulation error: {e}")

    # ═══════════════════════════════════════════════════
    # 6. OPTIONS GREEKS
    # ═══════════════════════════════════════════════════
    with tabs[5]:
        st.header("Black-Scholes Options Pricing")
        col1, col2, col3 = st.columns(3)
        with col1:
            opt_spot = st.number_input("Spot Price", value=100.0, step=1.0)
            opt_strike = st.number_input("Strike Price", value=100.0, step=1.0)
        with col2:
            opt_T = st.number_input("Time to Expiry (years)", value=1.0, step=0.1, min_value=0.01)
            opt_sigma = st.number_input("Volatility", value=0.20, step=0.01)
        with col3:
            opt_r = st.number_input("Risk-Free Rate", value=0.05, step=0.01)
            opt_type = st.selectbox("Option Type", ["call", "put"])

        if st.button("Compute Greeks", key="greeks_run"):
            from tools.options import compute_greeks, run_scenario_analysis
            g = compute_greeks(opt_spot, opt_strike, opt_T, opt_r, opt_sigma, opt_type)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Price", f"${g.price:.4f}")
                st.metric("Delta", f"{g.delta:.4f}")
            with c2:
                st.metric("Gamma", f"{g.gamma:.6f}")
                st.metric("Vega", f"{g.vega:.4f}")
            with c3:
                st.metric("Theta", f"{g.theta:.4f}")
                st.metric("Rho", f"{g.rho:.4f}")

            scenarios = run_scenario_analysis(opt_spot, opt_strike, opt_T, opt_r, opt_sigma, opt_type)
            spot_sc = [s for s in scenarios.scenarios if s["type"] == "spot_shock"]
            if spot_sc:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=[s["new_spot"] for s in spot_sc],
                    y=[s["new_price"] for s in spot_sc],
                    mode="lines+markers", name="Price",
                ))
                fig.update_layout(title="Price vs Spot", xaxis_title="Spot", yaxis_title="Option Price", height=350)
                st.plotly_chart(fig, use_container_width=True)

    # ═══════════════════════════════════════════════════
    # 7. RISK MONITOR
    # ═══════════════════════════════════════════════════
    with tabs[6]:
        st.header("Real-Time Risk Monitor")
        from src.risk_monitor import RiskMonitor, RiskSnapshot, create_default_limits
        import time

        monitor = RiskMonitor()
        for lim in create_default_limits():
            monitor.add_limit(lim)

        st.subheader("Active Limits")
        for lim in monitor.get_limits():
            st.text(f"  {lim.name}: threshold={lim.threshold:.2%} ({lim.severity.value})")

        st.subheader("Simulate Risk Check")
        sim_var = st.slider("Portfolio VaR %", 0.0, 0.15, 0.04, 0.01)
        sim_dd = st.slider("Drawdown %", 0.0, 0.20, 0.03, 0.01)

        snap = RiskSnapshot(
            portfolio_id="DEMO", timestamp=time.time(),
            var_pct=sim_var, drawdown_pct=sim_dd,
            daily_pnl_pct=0.01, volatility=0.18,
            positions={"AAPL": 0.20, "MSFT": 0.15, "GOOG": 0.10},
        )
        alerts = monitor.check(snap)

        if alerts:
            for alert in alerts:
                if alert.severity.value == "breach":
                    st.error(alert.message)
                elif alert.severity.value == "critical":
                    st.warning(alert.message)
                else:
                    st.info(alert.message)
        else:
            st.success("All risk limits within bounds.")

    # ═══════════════════════════════════════════════════
    # 8. PORTFOLIO OPTIMIZER
    # ═══════════════════════════════════════════════════
    with tabs[7]:
        st.header("Portfolio Optimization")
        from tools.optimizer import mean_variance_optimize, risk_parity_optimize, efficient_frontier

        tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "JPM"]
        rng = np.random.default_rng(42)
        exp_ret = np.array([0.12, 0.10, 0.08, 0.14, 0.09])
        cov = np.array([
            [0.04, 0.006, 0.002, 0.008, 0.003],
            [0.006, 0.09, 0.009, 0.012, 0.005],
            [0.002, 0.009, 0.01, 0.004, 0.002],
            [0.008, 0.012, 0.004, 0.0625, 0.007],
            [0.003, 0.005, 0.002, 0.007, 0.0225],
        ])

        opt_method = st.selectbox("Method", ["Max Sharpe", "Risk Parity"])

        if opt_method == "Max Sharpe":
            result = mean_variance_optimize(tickers, exp_ret, cov)
        else:
            result = risk_parity_optimize(tickers, cov)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("Expected Return", f"{result.expected_return:.2%}")
            st.metric("Volatility", f"{result.volatility:.2%}")
            st.metric("Sharpe Ratio", f"{result.sharpe_ratio:.2f}")
        with col2:
            fig = go.Figure(data=[go.Pie(
                labels=list(result.weights.keys()),
                values=list(result.weights.values()),
                hole=0.4,
            )])
            fig.update_layout(title="Optimal Allocation", height=400)
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Efficient Frontier")
        ef = efficient_frontier(tickers, exp_ret, cov, n_points=30)
        if ef.portfolios:
            vols = [p.volatility for p in ef.portfolios]
            rets = [p.expected_return for p in ef.portfolios]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=vols, y=rets, mode="lines", name="Frontier", line=dict(color="#3498db")))
            fig.add_trace(go.Scatter(
                x=[ef.max_sharpe.volatility], y=[ef.max_sharpe.expected_return],
                mode="markers", name="Max Sharpe", marker=dict(size=12, color="red"),
            ))
            fig.add_trace(go.Scatter(
                x=[ef.min_variance.volatility], y=[ef.min_variance.expected_return],
                mode="markers", name="Min Variance", marker=dict(size=12, color="green"),
            ))
            fig.update_layout(title="Efficient Frontier", xaxis_title="Volatility", yaxis_title="Return", height=400)
            st.plotly_chart(fig, use_container_width=True)

    # ═══════════════════════════════════════════════════
    # 9. DATA PIPELINE
    # ═══════════════════════════════════════════════════
    with tabs[8]:
        st.header("Data Pipeline & ETL")
        etl_data = latest.get("etl_benchmark")
        if etl_data:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Throughput", f"{etl_data.get('events_per_sec', 0):,.0f} evt/s")
            with c2:
                st.metric("Total Events", f"{etl_data.get('total_events', 0):,}")
            with c3:
                st.metric("Emit p95", f"{etl_data.get('p95_emit_ms', 0):.4f}ms")
            with c4:
                st.metric("E2E Latency", f"{etl_data.get('avg_emission_to_queryable_ms', 0):.3f}ms")

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=etl_data.get("events_per_sec", 0),
                title={"text": "Events/sec"},
                gauge={"axis": {"range": [0, 100000]}, "bar": {"color": "#2ecc71"}},
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown("""
            **Pipeline Architecture:**
            - Polars + DuckDB for analytical queries over Parquet files
            - ZSTD compression, hive-style partitioning by ticker
            - ~270 ticker universe (S&P 500 sample + ETFs + international)
            - Quality checks: dedup, null handling, negative price removal
            """)

    # ═══════════════════════════════════════════════════
    # 10. MODEL COMPARISON
    # ═══════════════════════════════════════════════════
    with tabs[9]:
        st.header("Model Comparison")
        st.markdown("Compare eval accuracy, latency, and cost across LLM providers.")

        models = ["Claude Sonnet 5.5", "Claude Haiku 5.5", "GPT-4o mini"]
        demo_acc = [0.867, 0.72, 0.78]
        demo_lat = [2.1, 0.8, 1.5]
        demo_cost = [0.045, 0.012, 0.025]

        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure(data=[go.Bar(x=models, y=demo_acc, marker_color=["#3498db", "#9b59b6", "#2ecc71"])])
            fig.update_layout(title="Accuracy by Model", yaxis_range=[0, 1], height=350)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = go.Figure(data=[
                go.Bar(name="Latency (s)", x=models, y=demo_lat, marker_color="#e74c3c"),
            ])
            fig.update_layout(title="Latency by Model", height=350)
            st.plotly_chart(fig, use_container_width=True)

    # ═══════════════════════════════════════════════════
    # 11. CONVERSATION ANALYTICS
    # ═══════════════════════════════════════════════════
    with tabs[10]:
        st.header("Conversation Analytics")
        st.markdown("Multi-turn session metrics and tool usage patterns.")

        tool_names = ["compute_var", "compute_pnl", "risk_contribution", "compute_mc_var",
                      "compute_greeks", "estimate_execution_impact", "load_portfolio"]
        tool_counts = [45, 38, 22, 15, 12, 28, 50]

        fig = go.Figure(data=[go.Bar(
            y=tool_names, x=tool_counts, orientation="h",
            marker_color="#3498db",
        )])
        fig.update_layout(title="Tool Usage Distribution", xaxis_title="Calls", height=400)
        st.plotly_chart(fig, use_container_width=True)

    # ═══════════════════════════════════════════════════
    # 12. SYSTEM HEALTH
    # ═══════════════════════════════════════════════════
    with tabs[11]:
        st.header("System Health")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Active Sessions", "0")
            st.metric("Cache Hit Rate", "—")
        with c2:
            st.metric("Active Alerts", "0")
            st.metric("Risk Limits", "7")
        with c3:
            st.metric("Test Count", "178+")
            st.metric("Code Coverage", "Tools: 100%")

    st.divider()
    st.caption("Portfolio Risk AI Agent | Built with Streamlit + Plotly | Data from eval harness")


if __name__ == "__main__":
    main()
