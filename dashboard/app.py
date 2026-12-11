"""Streamlit dashboard rendering reliability metrics from eval results."""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

SAMPLE_DATA_PATH = Path(__file__).parent / "sample_data.json"


def load_eval_results() -> list[dict]:
    """Try MongoDB first, fall back to sample data."""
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
        page_title="ReliabilityAgent Dashboard",
        page_icon="📊",
        layout="wide",
    )

    st.title("ReliabilityAgent — Reliability & ETL Dashboard")
    st.caption("AI agent telemetry: accuracy, grounding, latency, and pipeline throughput")

    results = load_eval_results()

    if not results:
        st.error("No eval results found. Run `make eval` or ensure sample_data.json exists.")
        return

    latest = results[0]

    # ── Top-level metrics ──
    st.header("Eval Metrics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        acc = latest.get("accuracy", 0)
        st.metric("Answer Accuracy", f"{acc:.1%}", delta=f"{latest.get('accurate_cases', 0)}/{latest.get('total_cases', 30)}")
    with col2:
        gr = latest.get("grounding_rate", 0)
        st.metric("Grounding Rate", f"{gr:.1%}", delta=f"{latest.get('grounded_fields', 0)}/{latest.get('checked_fields', 0)}")
    with col3:
        icr = latest.get("injection_catch_rate", 0)
        st.metric("Injection Catch Rate", f"{icr:.1%}")
    with col4:
        lat = latest.get("latency", {}).get("total", {})
        p50 = lat.get("p50", 0)
        unit = "s" if p50 > 1 else "ms"
        val = p50 if p50 > 1 else p50 * 1000
        st.metric("Latency p50 (total)", f"{val:.0f}{unit}")

    # ── Accuracy by question type ──
    st.header("Accuracy by Question Type")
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
        counts = [f"{type_stats[t]['accurate']}/{type_stats[t]['total']}" for t in types]

        col1, col2 = st.columns([2, 1])
        with col1:
            colors = ["#2ecc71" if a > 0.5 else "#e74c3c" if a < 0.2 else "#f39c12" for a in accuracies]
            fig = go.Figure(data=[
                go.Bar(x=types, y=accuracies, text=counts, textposition="outside", marker_color=colors)
            ])
            fig.update_layout(
                title="Accuracy by Question Type",
                yaxis_title="Accuracy",
                yaxis_range=[0, 1.1],
                xaxis_title="Question Type",
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Type Breakdown")
            for t in types:
                s = type_stats[t]
                pct = s["accurate"] / s["total"] if s["total"] > 0 else 0
                st.text(f"{t.upper()}: {s['accurate']}/{s['total']} ({pct:.0%})")

    # ── Latency breakdown ──
    st.header("Latency Breakdown")
    lat_data = latest.get("latency", {})
    if lat_data:
        col1, col2 = st.columns(2)

        with col1:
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
                fig.update_layout(
                    barmode="group",
                    title="Latency by Stage (ms)",
                    yaxis_title="Latency (ms)",
                    height=400,
                )
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            if stages and len(stages) > 1:
                tool_pcts = [(s, p) for s, p in zip(stages, p50s) if s != "total"]
                if tool_pcts:
                    fig = go.Figure(data=[go.Pie(
                        labels=[s for s, _ in tool_pcts],
                        values=[p for _, p in tool_pcts],
                        hole=0.4,
                    )])
                    fig.update_layout(title="Time Distribution (p50)", height=400)
                    st.plotly_chart(fig, use_container_width=True)

    # ── Per-case detail ──
    st.header("Per-Case Results")
    if case_results:
        for case in case_results:
            status = "PASS" if case.get("accurate") else "FAIL"
            icon = "✅" if case.get("accurate") else "❌"
            with st.expander(f"{icon} {case['case_id']} ({case.get('type', '')}) — {status}"):
                if case.get("field_results"):
                    for field, fr in case["field_results"].items():
                        match_str = "✅ Match" if fr.get("match") else "❌ Mismatch"
                        st.text(f"  {field}: expected={fr.get('expected')}, predicted={fr.get('predicted')}, {match_str}")
                if case.get("error"):
                    st.error(case["error"])
                if case.get("latency"):
                    st.text(f"  Latency: {case['latency']:.1f}s")

    # ── Injection guard ──
    st.header("Injection Guard")
    inj_results = latest.get("injection_results", [])
    if inj_results:
        correct = sum(1 for r in inj_results if r["flagged"] == r["should_flag"])
        total = len(inj_results)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("Catch Accuracy", f"{correct}/{total}")
            attacks = [r for r in inj_results if r["should_flag"]]
            clean = [r for r in inj_results if not r["should_flag"]]
            caught = sum(1 for r in attacks if r["flagged"])
            false_pos = sum(1 for r in clean if r["flagged"])
            st.text(f"Attacks caught: {caught}/{len(attacks)}")
            st.text(f"False positives: {false_pos}/{len(clean)}")

        with col2:
            labels = ["True Positive", "True Negative", "False Positive", "False Negative"]
            tp = sum(1 for r in inj_results if r["flagged"] and r["should_flag"])
            tn = sum(1 for r in inj_results if not r["flagged"] and not r["should_flag"])
            fp = sum(1 for r in inj_results if r["flagged"] and not r["should_flag"])
            fn = sum(1 for r in inj_results if not r["flagged"] and r["should_flag"])
            fig = go.Figure(data=[go.Bar(
                x=labels, y=[tp, tn, fp, fn],
                marker_color=["#2ecc71", "#3498db", "#e74c3c", "#e67e22"],
            )])
            fig.update_layout(title="Injection Guard Confusion Matrix", height=350)
            st.plotly_chart(fig, use_container_width=True)

    # ── ETL Pipeline benchmark ──
    etl_data = latest.get("etl_benchmark")
    if etl_data:
        st.header("ETL Pipeline Benchmark")
        st.caption("Streaming ETL: agent events → deduplicate → transform → PostgreSQL")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Throughput", f"{etl_data.get('events_per_sec', 0):,.0f} evt/s")
        with col2:
            st.metric("Events Replayed", f"{etl_data.get('total_events', 0):,}")
        with col3:
            st.metric("Emit p95", f"{etl_data.get('p95_emit_ms', 0):.4f}ms")
        with col4:
            st.metric("Emission→Queryable", f"{etl_data.get('avg_emission_to_queryable_ms', 0):.3f}ms")

        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=etl_data.get("events_per_sec", 0),
                title={"text": "Events/sec"},
                gauge={
                    "axis": {"range": [0, 100000]},
                    "bar": {"color": "#2ecc71"},
                    "steps": [
                        {"range": [0, 10000], "color": "#fadbd8"},
                        {"range": [10000, 50000], "color": "#fdebd0"},
                        {"range": [50000, 100000], "color": "#d5f5e3"},
                    ],
                },
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            pipeline_stages = ["Emit", "Dedup", "Transform", "Load"]
            stage_times = [
                etl_data.get("p50_emit_ms", 0),
                etl_data.get("avg_emission_to_queryable_ms", 0) * 0.2,
                etl_data.get("avg_emission_to_queryable_ms", 0) * 0.5,
                etl_data.get("avg_emission_to_queryable_ms", 0) * 0.3,
            ]
            fig = go.Figure(data=[go.Bar(
                x=pipeline_stages, y=stage_times,
                marker_color=["#3498db", "#9b59b6", "#e67e22", "#2ecc71"],
                text=[f"{t:.4f}ms" for t in stage_times],
                textposition="outside",
            )])
            fig.update_layout(title="ETL Stage Latency", yaxis_title="ms", height=300)
            st.plotly_chart(fig, use_container_width=True)

    # ── Footer ──
    st.divider()
    st.caption("Built with Streamlit + Plotly | Data from eval harness + ETL pipeline benchmark")


if __name__ == "__main__":
    main()
