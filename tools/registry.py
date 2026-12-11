"""Tool registry: maps tool names to functions and their JSON schemas for LLM tool-calling."""
from __future__ import annotations

from typing import Any, Callable

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "load_portfolio",
        "description": "Load a portfolio by ID. Returns holdings, quantities, and total market value.",
        "input_schema": {
            "type": "object",
            "properties": {
                "portfolio_id": {
                    "type": "string",
                    "description": "The portfolio identifier (e.g. 'P001')",
                },
            },
            "required": ["portfolio_id"],
        },
    },
    {
        "name": "load_market_snapshot",
        "description": "Load current market prices and historical returns for given tickers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "tickers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of ticker symbols. If omitted, loads all available.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "compute_var",
        "description": (
            "Compute Value at Risk for a portfolio. Returns VaR as percentage and dollar amount. "
            "Methods: 'historical' (default) or 'parametric'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "portfolio_id": {"type": "string", "description": "Portfolio identifier"},
                "confidence": {
                    "type": "number",
                    "description": "Confidence level (default 0.95)",
                    "default": 0.95,
                },
                "method": {
                    "type": "string",
                    "enum": ["historical", "parametric"],
                    "description": "VaR calculation method",
                    "default": "historical",
                },
            },
            "required": ["portfolio_id"],
        },
    },
    {
        "name": "compute_pnl_scenario",
        "description": (
            "Compute portfolio P&L under a hypothetical price scenario. "
            "Provide shocks as {ticker: pct_change}, e.g. {'AAPL': -0.03} for a 3% drop."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "portfolio_id": {"type": "string"},
                "shocks": {
                    "type": "object",
                    "additionalProperties": {"type": "number"},
                    "description": "Map of ticker to percentage shock",
                },
            },
            "required": ["portfolio_id", "shocks"],
        },
    },
    {
        "name": "estimate_execution_impact",
        "description": (
            "Estimate the market impact of executing a trade. "
            "Models: 'linear', 'sqrt', or 'orderbook'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "side": {"type": "string", "enum": ["buy", "sell"]},
                "quantity": {"type": "integer", "description": "Number of shares"},
                "model": {
                    "type": "string",
                    "enum": ["linear", "sqrt", "orderbook"],
                    "default": "linear",
                },
            },
            "required": ["ticker", "side", "quantity"],
        },
    },
    {
        "name": "risk_contribution",
        "description": (
            "Compute each position's contribution to total portfolio risk (VaR decomposition). "
            "Returns marginal contributions, component VaR, and diversification ratio."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "portfolio_id": {"type": "string"},
                "confidence": {"type": "number", "default": 0.95},
            },
            "required": ["portfolio_id"],
        },
    },
]


def get_tool_executor() -> dict[str, Callable]:
    from tools.execution import estimate_execution_impact
    from tools.market import load_market_snapshot
    from tools.pnl import compute_pnl_scenario
    from tools.portfolio import load_portfolio
    from tools.risk import risk_contribution
    from tools.var import compute_var

    return {
        "load_portfolio": lambda **kw: load_portfolio(**kw).model_dump(),
        "load_market_snapshot": lambda **kw: load_market_snapshot(
            kw.get("tickers")
        ).model_dump(),
        "compute_var": _execute_var,
        "compute_pnl_scenario": _execute_pnl,
        "estimate_execution_impact": lambda **kw: estimate_execution_impact(
            ticker=kw["ticker"],
            side=kw["side"],
            quantity=kw["quantity"],
            model=kw.get("model", "linear"),
        ).model_dump(),
        "risk_contribution": _execute_risk,
    }


def _execute_var(**kw: Any) -> dict:
    from tools.market import load_market_snapshot
    from tools.portfolio import load_portfolio
    from tools.var import compute_var

    portfolio = load_portfolio(kw["portfolio_id"])
    tickers = [h.ticker for h in portfolio.holdings]
    snapshot = load_market_snapshot(tickers)
    result = compute_var(
        portfolio=portfolio,
        snapshot=snapshot,
        confidence=kw.get("confidence", 0.95),
        method=kw.get("method", "historical"),
    )
    return result.model_dump()


def _execute_pnl(**kw: Any) -> dict:
    from tools.market import load_market_snapshot
    from tools.pnl import compute_pnl_scenario
    from tools.portfolio import load_portfolio

    portfolio = load_portfolio(kw["portfolio_id"])
    tickers = [h.ticker for h in portfolio.holdings]
    snapshot = load_market_snapshot(tickers)
    result = compute_pnl_scenario(
        portfolio=portfolio,
        snapshot=snapshot,
        shocks=kw["shocks"],
    )
    return result.model_dump()


def _execute_risk(**kw: Any) -> dict:
    from tools.market import load_market_snapshot
    from tools.portfolio import load_portfolio
    from tools.risk import risk_contribution

    portfolio = load_portfolio(kw["portfolio_id"])
    tickers = [h.ticker for h in portfolio.holdings]
    snapshot = load_market_snapshot(tickers)
    result = risk_contribution(
        portfolio=portfolio,
        snapshot=snapshot,
        confidence=kw.get("confidence", 0.95),
    )
    return result.model_dump()
