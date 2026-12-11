from __future__ import annotations

import numpy as np
from scipy import stats

from src.models import (
    MarketSnapshot,
    Portfolio,
    RiskContribution,
    RiskContributionResult,
)


def risk_contribution(
    portfolio: Portfolio,
    snapshot: MarketSnapshot,
    confidence: float = 0.95,
) -> RiskContributionResult:
    tickers = [h.ticker for h in portfolio.holdings]
    quantities = np.array([h.quantity for h in portfolio.holdings], dtype=float)
    prices = np.array([snapshot.latest_prices[t] for t in tickers], dtype=float)
    weights = (quantities * prices) / portfolio.total_value

    n_days = len(snapshot.returns_matrix[tickers[0]])
    returns_array = np.column_stack([
        np.array(snapshot.returns_matrix[t][:n_days]) for t in tickers
    ])

    cov_matrix = np.cov(returns_array, rowvar=False)
    port_var = float(weights @ cov_matrix @ weights)
    port_sigma = np.sqrt(port_var)

    z = stats.norm.ppf(confidence)
    total_var_pct = z * port_sigma
    total_var_dollar = total_var_pct * portfolio.total_value

    marginal = (cov_matrix @ weights) / port_sigma
    component_var_pcts = weights * marginal * z

    individual_vars = np.array([
        z * np.std(snapshot.returns_matrix[t], ddof=1) for t in tickers
    ])
    individual_var_sum = float(np.sum(weights * individual_vars))
    div_ratio = total_var_pct / individual_var_sum if individual_var_sum > 0 else 1.0

    contributions = []
    for i, ticker in enumerate(tickers):
        comp_var = component_var_pcts[i] * portfolio.total_value
        pct_of_total = (component_var_pcts[i] / total_var_pct * 100) if total_var_pct > 0 else 0
        contributions.append(RiskContribution(
            ticker=ticker,
            weight=round(float(weights[i]), 6),
            marginal_contribution=round(float(marginal[i]), 6),
            component_var=round(float(comp_var), 2),
            pct_of_total=round(float(pct_of_total), 2),
        ))

    return RiskContributionResult(
        portfolio_id=portfolio.portfolio_id,
        total_var=round(float(total_var_dollar), 2),
        confidence=confidence,
        contributions=contributions,
        diversification_ratio=round(float(div_ratio), 4),
    )
