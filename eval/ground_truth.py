"""Deterministic ground-truth calculator.

Computes expected values by calling the same tools the agent uses,
removing the LLM from the equation. These values become the eval gold standard.
"""
from __future__ import annotations

from typing import Any

from tools.market import load_market_snapshot
from tools.portfolio import load_portfolio
from tools.var import compute_var
from tools.pnl import compute_pnl_scenario
from tools.execution import estimate_execution_impact
from tools.risk import risk_contribution


def compute_var_ground_truth(
    portfolio_id: str,
    confidence: float = 0.95,
    method: str = "historical",
) -> dict[str, float]:
    """Compute deterministic VaR ground truth."""
    portfolio = load_portfolio(portfolio_id)
    tickers = [h.ticker for h in portfolio.holdings]
    snapshot = load_market_snapshot(tickers)

    result = compute_var(
        portfolio=portfolio,
        snapshot=snapshot,
        confidence=confidence,
        method=method,
    )

    return {
        "var_pct": round(result.var_pct, 6),
        "var_dollar": round(result.var_dollar, 2),
    }


def compute_pnl_ground_truth(
    portfolio_id: str,
    shocks: dict[str, float],
) -> dict[str, float]:
    """Compute deterministic P&L ground truth."""
    portfolio = load_portfolio(portfolio_id)
    tickers = [h.ticker for h in portfolio.holdings]
    snapshot = load_market_snapshot(tickers)

    result = compute_pnl_scenario(
        portfolio=portfolio,
        snapshot=snapshot,
        shocks=shocks,
    )

    output: dict[str, float] = {
        "total_pnl": round(result.total_pnl, 2),
        "pnl_pct": round(result.pnl_pct, 6),
    }
    for pos in result.position_pnls:
        output[f"pnl_{pos.ticker}"] = round(pos.pnl, 2)

    return output


def compute_execution_ground_truth(
    ticker: str,
    side: str,
    quantity: int,
    model: str = "linear",
) -> dict[str, float]:
    """Compute deterministic execution impact ground truth."""
    result = estimate_execution_impact(
        ticker=ticker,
        side=side,
        quantity=quantity,
        model=model,
    )

    return {
        "impact_bps": round(result.impact_bps, 4),
        "estimated_cost": round(result.estimated_cost, 2),
        "mid_price": round(result.mid_price, 4),
    }


def compute_risk_ground_truth(
    portfolio_id: str,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Compute deterministic risk contribution ground truth."""
    portfolio = load_portfolio(portfolio_id)
    tickers = [h.ticker for h in portfolio.holdings]
    snapshot = load_market_snapshot(tickers)

    result = risk_contribution(
        portfolio=portfolio,
        snapshot=snapshot,
        confidence=confidence,
    )

    output: dict[str, float] = {
        "total_var": round(result.total_var, 6),
        "diversification_ratio": round(result.diversification_ratio, 4),
    }
    for contrib in result.contributions:
        output[f"weight_{contrib.ticker}"] = round(contrib.weight, 6)
        output[f"marginal_var_{contrib.ticker}"] = round(contrib.marginal_contribution, 6)

    return output


def compute_ground_truth(case: dict[str, Any]) -> dict[str, float]:
    """Dispatch to the right ground-truth calculator based on case type."""
    ctype = case["type"]

    if ctype == "var":
        return compute_var_ground_truth(
            portfolio_id=case["portfolio_id"],
            confidence=case.get("confidence", 0.95),
            method=case.get("method", "historical"),
        )
    elif ctype == "pnl":
        return compute_pnl_ground_truth(
            portfolio_id=case["portfolio_id"],
            shocks=case["shocks"],
        )
    elif ctype == "execution":
        return compute_execution_ground_truth(
            ticker=case["ticker"],
            side=case["side"],
            quantity=case["quantity"],
            model=case.get("model", "linear"),
        )
    elif ctype == "risk":
        return compute_risk_ground_truth(
            portfolio_id=case["portfolio_id"],
            confidence=case.get("confidence", 0.95),
        )
    else:
        raise ValueError(f"Unknown case type: {ctype}")
