from __future__ import annotations

import numpy as np
from scipy import stats

from src.models import MarketSnapshot, Portfolio, VaRMethod, VaRResult


def compute_var(
    portfolio: Portfolio,
    snapshot: MarketSnapshot,
    confidence: float = 0.95,
    method: VaRMethod = VaRMethod.HISTORICAL,
) -> VaRResult:
    tickers = [h.ticker for h in portfolio.holdings]
    quantities = np.array([h.quantity for h in portfolio.holdings], dtype=float)
    prices = np.array([snapshot.latest_prices[t] for t in tickers], dtype=float)
    weights = (quantities * prices) / portfolio.total_value

    n_days = len(snapshot.returns_matrix[tickers[0]])
    returns_array = np.column_stack([
        np.array(snapshot.returns_matrix[t][:n_days]) for t in tickers
    ])
    portfolio_returns = returns_array @ weights

    if method == VaRMethod.HISTORICAL:
        var_pct = -np.percentile(portfolio_returns, (1 - confidence) * 100)
    else:
        mu = np.mean(portfolio_returns)
        sigma = np.std(portfolio_returns, ddof=1)
        z = stats.norm.ppf(confidence)
        var_pct = -(mu - z * sigma)

    var_dollar = var_pct * portfolio.total_value

    return VaRResult(
        method=method,
        confidence=confidence,
        portfolio_id=portfolio.portfolio_id,
        var_pct=round(float(var_pct), 6),
        var_dollar=round(float(var_dollar), 2),
        portfolio_value=portfolio.total_value,
        lookback_days=n_days,
    )
