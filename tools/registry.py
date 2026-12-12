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
    {
        "name": "compute_greeks",
        "description": (
            "Compute Black-Scholes option price and Greeks (delta, gamma, vega, theta, rho). "
            "Supports call and put options."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "spot": {"type": "number", "description": "Current underlying price"},
                "strike": {"type": "number", "description": "Option strike price"},
                "time_to_expiry": {"type": "number", "description": "Years to expiration"},
                "risk_free_rate": {"type": "number", "default": 0.05},
                "volatility": {"type": "number", "description": "Annualized volatility"},
                "option_type": {"type": "string", "enum": ["call", "put"], "default": "call"},
            },
            "required": ["spot", "strike", "time_to_expiry", "volatility"],
        },
    },
    {
        "name": "compute_mc_var",
        "description": (
            "Compute Monte Carlo VaR and CVaR (Expected Shortfall) using correlated simulations. "
            "Uses Cholesky decomposition for correlation structure. "
            "Methods: 'parametric' (multivariate normal) or 'historical' (bootstrap)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "portfolio_id": {"type": "string"},
                "confidence": {"type": "number", "default": 0.95},
                "n_simulations": {
                    "type": "integer",
                    "default": 10000,
                    "description": "Number of simulations (10000, 100000, or 1000000)",
                },
                "method": {
                    "type": "string",
                    "enum": ["parametric", "historical"],
                    "default": "parametric",
                },
            },
            "required": ["portfolio_id"],
        },
    },
]


def get_tool_executor() -> dict[str, Callable]:
    from tools.execution import estimate_execution_impact
    from tools.pnl import compute_pnl_scenario
    from tools.var import compute_var
    from tools.risk import risk_contribution

    load_portfolio, load_market_snapshot = _get_data_loaders()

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
        "compute_mc_var": _execute_mc_var,
        "compute_greeks": _execute_greeks,
    }


def _get_data_loaders():
    """Return the appropriate data loader functions based on config."""
    from src.config import settings
    if settings.market_data_source == "csv":
        from tools.market import load_market_snapshot
        from tools.portfolio import load_portfolio
        return load_portfolio, load_market_snapshot
    try:
        from market_data.bridge import load_market_snapshot_real, load_portfolio_real
        return load_portfolio_real, load_market_snapshot_real
    except ImportError:
        from tools.market import load_market_snapshot
        from tools.portfolio import load_portfolio
        return load_portfolio, load_market_snapshot


def _execute_var(**kw: Any) -> dict:
    from tools.var import compute_var
    load_portfolio, load_market_snapshot = _get_data_loaders()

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
    from tools.pnl import compute_pnl_scenario
    load_portfolio, load_market_snapshot = _get_data_loaders()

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
    from tools.risk import risk_contribution
    load_portfolio, load_market_snapshot = _get_data_loaders()

    portfolio = load_portfolio(kw["portfolio_id"])
    tickers = [h.ticker for h in portfolio.holdings]
    snapshot = load_market_snapshot(tickers)
    result = risk_contribution(
        portfolio=portfolio,
        snapshot=snapshot,
        confidence=kw.get("confidence", 0.95),
    )
    return result.model_dump()


def _execute_mc_var(**kw: Any) -> dict:
    from tools.monte_carlo import compute_mc_var_from_portfolio
    from dataclasses import asdict

    result = compute_mc_var_from_portfolio(
        portfolio_id=kw["portfolio_id"],
        confidence=kw.get("confidence", 0.95),
        n_simulations=kw.get("n_simulations", 10_000),
        method=kw.get("method", "parametric"),
    )
    return asdict(result)


def _execute_greeks(**kw: Any) -> dict:
    from tools.options import compute_greeks
    from dataclasses import asdict
    result = compute_greeks(
        spot=kw["spot"],
        strike=kw["strike"],
        T=kw["time_to_expiry"],
        r=kw.get("risk_free_rate", 0.05),
        sigma=kw["volatility"],
        option_type=kw.get("option_type", "call"),
    )
    return asdict(result)
