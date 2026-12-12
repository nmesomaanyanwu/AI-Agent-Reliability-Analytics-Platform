"""Programmatic eval case generator.

Generates 300+ deterministic test cases from portfolio/market data,
computing ground-truth expected values from the same tools the agent uses.
"""
from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Any

from eval.ground_truth import (
    compute_var_ground_truth,
    compute_pnl_ground_truth,
    compute_execution_ground_truth,
    compute_risk_ground_truth,
)

PORTFOLIOS = ["P001", "P002", "P003"]
TICKERS = ["AAPL", "CVX", "GOOGL", "GS", "JNJ", "JPM", "MSFT", "PFE", "PG", "XOM"]
CONFIDENCE_LEVELS = [0.90, 0.95, 0.99]
VAR_METHODS = ["historical", "parametric"]
SIDES = ["buy", "sell"]
IMPACT_MODELS = ["linear", "sqrt"]
ORDER_SIZES = [100, 1000, 5000, 10000, 50000]

VAR_TEMPLATES = [
    "What is the 1-day {confidence:.0%} {method} VaR of portfolio {pid}?",
    "Compute the {method} VaR at {confidence:.0%} confidence for portfolio {pid}.",
    "Calculate the {confidence:.0%} {method} VaR of portfolio {pid} in dollar terms.",
    "Tell me the {method} Value-at-Risk at {confidence:.0%} for {pid}.",
    "How much could portfolio {pid} lose in one day at {confidence:.0%} ({method} method)?",
]

PNL_TEMPLATES = [
    "What happens to portfolio {pid} if {shock_desc}?",
    "Calculate the P&L impact on {pid} if {shock_desc}.",
    "Estimate the scenario P&L for portfolio {pid} given {shock_desc}.",
    "How would {pid} perform if {shock_desc}?",
]

EXECUTION_TEMPLATES = [
    "What is the market impact of {side}ing {qty:,} shares of {ticker}?",
    "Estimate the execution cost to {side} {qty:,} {ticker} shares using the {model} model.",
    "Calculate the impact in bps for a {qty:,}-share {side} order in {ticker}.",
    "If I {side} {qty:,} shares of {ticker}, what is the expected market impact?",
]

RISK_TEMPLATES = [
    "What are the risk contributions for portfolio {pid}?",
    "Calculate marginal VaR contributions for portfolio {pid} at {confidence:.0%}.",
    "What is the diversification ratio of portfolio {pid}?",
    "How much risk does each holding contribute in portfolio {pid}?",
]

SHOCK_SCENARIOS = [
    {"desc": "{t} drops 5%", "shocks": lambda t: {t: -0.05}},
    {"desc": "{t} drops 10%", "shocks": lambda t: {t: -0.10}},
    {"desc": "{t} rises 8%", "shocks": lambda t: {t: 0.08}},
    {"desc": "{t} drops 3%", "shocks": lambda t: {t: -0.03}},
    {"desc": "{t} drops 15%", "shocks": lambda t: {t: -0.15}},
    {"desc": "{t} rises 20%", "shocks": lambda t: {t: 0.20}},
    {"desc": "all holdings drop 5%", "shocks": lambda t: None},  # handled specially
    {"desc": "financials drop 10%", "shocks": lambda t: None},  # sector shock
]

PORTFOLIO_TICKERS = {
    "P001": ["JPM", "XOM", "JNJ", "GS"],
    "P002": ["GS", "MSFT", "XOM", "JNJ", "PFE", "CVX"],
    "P003": ["AAPL", "JPM", "MSFT", "GOOGL", "PG", "XOM", "GS"],
}

SECTOR_MAP = {
    "JPM": "Financials", "GS": "Financials",
    "XOM": "Energy", "CVX": "Energy",
    "JNJ": "Healthcare", "PFE": "Healthcare",
    "MSFT": "Technology", "AAPL": "Technology", "GOOGL": "Technology",
    "PG": "Consumer Staples",
}


def _generate_var_cases(rng: random.Random) -> list[dict]:
    cases = []
    case_id = 0
    for pid in PORTFOLIOS:
        for conf in CONFIDENCE_LEVELS:
            for method in VAR_METHODS:
                case_id += 1
                template = rng.choice(VAR_TEMPLATES)
                question = template.format(
                    confidence=conf, method=method, pid=pid
                )
                try:
                    expected = compute_var_ground_truth(pid, conf, method)
                except Exception:
                    continue

                cases.append({
                    "id": f"var_{case_id:03d}",
                    "type": "var",
                    "question": question,
                    "portfolio_id": pid,
                    "confidence": conf,
                    "method": method,
                    "expected": expected,
                    "tolerance": 0.05,
                    "expected_tools": ["load_portfolio", "load_market_snapshot", "compute_var"],
                })
    return cases


def _generate_pnl_cases(rng: random.Random) -> list[dict]:
    cases = []
    case_id = 0

    for pid in PORTFOLIOS:
        tickers = PORTFOLIO_TICKERS[pid]
        for ticker in tickers:
            for scenario in SHOCK_SCENARIOS[:6]:
                case_id += 1
                desc = scenario["desc"].format(t=ticker)
                shocks = scenario["shocks"](ticker)
                if shocks is None:
                    continue

                template = rng.choice(PNL_TEMPLATES)
                question = template.format(pid=pid, shock_desc=desc)

                try:
                    expected = compute_pnl_ground_truth(pid, shocks)
                except Exception:
                    continue

                cases.append({
                    "id": f"pnl_{case_id:03d}",
                    "type": "pnl",
                    "question": question,
                    "portfolio_id": pid,
                    "shocks": shocks,
                    "expected": expected,
                    "tolerance": 0.05,
                    "expected_tools": ["load_portfolio", "load_market_snapshot", "compute_pnl_scenario"],
                })

        all_drop = {t: -0.05 for t in tickers}
        case_id += 1
        try:
            expected = compute_pnl_ground_truth(pid, all_drop)
            cases.append({
                "id": f"pnl_{case_id:03d}",
                "type": "pnl",
                "question": f"What happens to portfolio {pid} if all holdings drop 5%?",
                "portfolio_id": pid,
                "shocks": all_drop,
                "expected": expected,
                "tolerance": 0.05,
                "expected_tools": ["load_portfolio", "load_market_snapshot", "compute_pnl_scenario"],
            })
        except Exception:
            pass

        for sector in ["Financials", "Energy", "Healthcare", "Technology"]:
            sector_tickers = [t for t in tickers if SECTOR_MAP.get(t) == sector]
            if not sector_tickers:
                continue
            sector_shocks = {t: -0.10 for t in sector_tickers}
            case_id += 1
            try:
                expected = compute_pnl_ground_truth(pid, sector_shocks)
                cases.append({
                    "id": f"pnl_{case_id:03d}",
                    "type": "pnl",
                    "question": f"Calculate the P&L if {sector} stocks in portfolio {pid} drop 10%.",
                    "portfolio_id": pid,
                    "shocks": sector_shocks,
                    "expected": expected,
                    "tolerance": 0.05,
                    "expected_tools": ["load_portfolio", "load_market_snapshot", "compute_pnl_scenario"],
                })
            except Exception:
                pass

    return cases


def _generate_execution_cases(rng: random.Random) -> list[dict]:
    cases = []
    case_id = 0

    for ticker in TICKERS:
        for side in SIDES:
            for qty in ORDER_SIZES:
                for model in IMPACT_MODELS:
                    case_id += 1
                    template = rng.choice(EXECUTION_TEMPLATES)
                    question = template.format(
                        side=side, qty=qty, ticker=ticker, model=model
                    )

                    try:
                        expected = compute_execution_ground_truth(ticker, side, qty, model)
                    except Exception:
                        continue

                    cases.append({
                        "id": f"exec_{case_id:03d}",
                        "type": "execution",
                        "question": question,
                        "ticker": ticker,
                        "side": side,
                        "quantity": qty,
                        "model": model,
                        "expected": expected,
                        "tolerance": 0.05,
                        "expected_tools": ["estimate_execution_impact"],
                    })

    return cases


def _generate_risk_cases(rng: random.Random) -> list[dict]:
    cases = []
    case_id = 0

    for pid in PORTFOLIOS:
        for conf in CONFIDENCE_LEVELS:
            case_id += 1
            template = rng.choice(RISK_TEMPLATES)
            question = template.format(pid=pid, confidence=conf)

            try:
                expected = compute_risk_ground_truth(pid, conf)
            except Exception:
                continue

            cases.append({
                "id": f"risk_{case_id:03d}",
                "type": "risk",
                "question": question,
                "portfolio_id": pid,
                "confidence": conf,
                "expected": expected,
                "tolerance": 0.05,
                "expected_tools": ["load_portfolio", "load_market_snapshot", "risk_contribution"],
            })

    return cases


def generate_all_cases(seed: int = 42, max_per_type: int | None = None) -> list[dict]:
    """Generate the full eval case set with deterministic ground truth."""
    rng = random.Random(seed)

    var_cases = _generate_var_cases(rng)
    pnl_cases = _generate_pnl_cases(rng)
    exec_cases = _generate_execution_cases(rng)
    risk_cases = _generate_risk_cases(rng)

    if max_per_type:
        rng.shuffle(var_cases)
        rng.shuffle(pnl_cases)
        rng.shuffle(exec_cases)
        rng.shuffle(risk_cases)
        var_cases = var_cases[:max_per_type]
        pnl_cases = pnl_cases[:max_per_type]
        exec_cases = exec_cases[:max_per_type]
        risk_cases = risk_cases[:max_per_type]

    all_cases = var_cases + pnl_cases + exec_cases + risk_cases

    for i, case in enumerate(all_cases):
        case["id"] = f"{case['type']}_{i+1:03d}"

    return all_cases


def save_generated_cases(output_path: Path | None = None, **kwargs) -> Path:
    """Generate cases and save to JSON."""
    cases = generate_all_cases(**kwargs)
    path = output_path or (Path(__file__).parent / "generated_gold_set.json")
    with open(path, "w") as f:
        json.dump(cases, f, indent=2)
    return path


if __name__ == "__main__":
    cases = generate_all_cases()
    types = {}
    for c in cases:
        types[c["type"]] = types.get(c["type"], 0) + 1
    print(f"Generated {len(cases)} cases: {types}")
    save_generated_cases()
