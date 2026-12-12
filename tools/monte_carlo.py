"""Monte Carlo VaR engine with correlated simulations.

Supports historical and parametric simulation methods, CVaR (Expected Shortfall),
Cholesky decomposition for correlation, and backtesting validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats


@dataclass
class MonteCarloVaRResult:
    portfolio_id: str
    method: str
    confidence: float
    n_simulations: int
    var_pct: float
    var_dollar: float
    cvar_pct: float
    cvar_dollar: float
    portfolio_value: float
    simulation_stats: dict[str, float] = field(default_factory=dict)
    per_asset_var: dict[str, float] = field(default_factory=dict)


@dataclass
class BacktestResult:
    n_observations: int
    n_exceedances: int
    expected_exceedances: float
    exceedance_rate: float
    kupiec_statistic: float
    kupiec_p_value: float
    kupiec_pass: bool
    christoffersen_statistic: float | None = None
    christoffersen_p_value: float | None = None
    christoffersen_pass: bool | None = None


def monte_carlo_var(
    weights: np.ndarray,
    returns_matrix: np.ndarray,
    portfolio_value: float,
    portfolio_id: str = "",
    confidence: float = 0.95,
    n_simulations: int = 10_000,
    method: str = "parametric",
    seed: int = 42,
) -> MonteCarloVaRResult:
    """Compute VaR and CVaR using Monte Carlo simulation.

    Args:
        weights: Portfolio weights (n_assets,)
        returns_matrix: Historical returns (n_days, n_assets)
        portfolio_value: Current portfolio value
        confidence: Confidence level (0.90, 0.95, 0.99)
        n_simulations: Number of simulated portfolio returns
        method: "parametric" (normal), "historical" (bootstrap)
        seed: Random seed for reproducibility
    """
    rng = np.random.default_rng(seed)
    n_days, n_assets = returns_matrix.shape

    if method == "parametric":
        mean_returns = np.mean(returns_matrix, axis=0)
        cov_matrix = np.cov(returns_matrix, rowvar=False)
        L = np.linalg.cholesky(cov_matrix + np.eye(n_assets) * 1e-10)
        z = rng.standard_normal((n_simulations, n_assets))
        simulated_returns = mean_returns + z @ L.T
    elif method == "historical":
        indices = rng.integers(0, n_days, size=n_simulations)
        simulated_returns = returns_matrix[indices]
    else:
        raise ValueError(f"Unknown method: {method}")

    portfolio_returns = simulated_returns @ weights

    var_pct = float(-np.percentile(portfolio_returns, (1 - confidence) * 100))
    var_dollar = var_pct * portfolio_value

    tail_returns = portfolio_returns[portfolio_returns <= -var_pct]
    if len(tail_returns) > 0:
        cvar_pct = float(-np.mean(tail_returns))
    else:
        cvar_pct = var_pct
    cvar_dollar = cvar_pct * portfolio_value

    per_asset_var = {}
    for i in range(n_assets):
        asset_returns = simulated_returns[:, i]
        per_asset_var[f"asset_{i}"] = float(-np.percentile(asset_returns, (1 - confidence) * 100))

    return MonteCarloVaRResult(
        portfolio_id=portfolio_id,
        method=method,
        confidence=confidence,
        n_simulations=n_simulations,
        var_pct=round(var_pct, 6),
        var_dollar=round(var_dollar, 2),
        cvar_pct=round(cvar_pct, 6),
        cvar_dollar=round(cvar_dollar, 2),
        portfolio_value=portfolio_value,
        simulation_stats={
            "mean_return": round(float(np.mean(portfolio_returns)), 6),
            "std_return": round(float(np.std(portfolio_returns)), 6),
            "skewness": round(float(stats.skew(portfolio_returns)), 4),
            "kurtosis": round(float(stats.kurtosis(portfolio_returns)), 4),
            "min_return": round(float(np.min(portfolio_returns)), 6),
            "max_return": round(float(np.max(portfolio_returns)), 6),
        },
        per_asset_var=per_asset_var,
    )


def compute_mc_var_from_portfolio(
    portfolio_id: str,
    confidence: float = 0.95,
    n_simulations: int = 10_000,
    method: str = "parametric",
) -> MonteCarloVaRResult:
    """Convenience function that loads portfolio/market data and runs MC VaR."""
    from tools.market import load_market_snapshot
    from tools.portfolio import load_portfolio

    portfolio = load_portfolio(portfolio_id)
    tickers = [h.ticker for h in portfolio.holdings]
    snapshot = load_market_snapshot(tickers)

    returns_list = []
    prices = []
    quantities = []
    for holding in portfolio.holdings:
        if holding.ticker in snapshot.returns_matrix:
            returns_list.append(snapshot.returns_matrix[holding.ticker])
            prices.append(snapshot.latest_prices.get(holding.ticker, holding.avg_cost))
            quantities.append(holding.quantity)

    min_len = min(len(r) for r in returns_list)
    returns_matrix = np.array([r[:min_len] for r in returns_list]).T

    values = np.array([p * q for p, q in zip(prices, quantities)])
    total_value = float(np.sum(values))
    weights = values / total_value

    result = monte_carlo_var(
        weights=weights,
        returns_matrix=returns_matrix,
        portfolio_value=total_value,
        portfolio_id=portfolio_id,
        confidence=confidence,
        n_simulations=n_simulations,
        method=method,
    )

    per_asset = {}
    for i, holding in enumerate(portfolio.holdings):
        if f"asset_{i}" in result.per_asset_var:
            per_asset[holding.ticker] = result.per_asset_var[f"asset_{i}"]
    result.per_asset_var = per_asset

    return result


def kupiec_test(
    actual_returns: np.ndarray,
    var_estimates: np.ndarray,
    confidence: float = 0.95,
) -> BacktestResult:
    """Kupiec proportion-of-failures test for VaR backtesting."""
    n = len(actual_returns)
    exceedances = actual_returns < -var_estimates
    n_exceed = int(np.sum(exceedances))
    p_expected = 1 - confidence
    p_actual = n_exceed / n if n > 0 else 0

    if n_exceed == 0 or n_exceed == n:
        lr_stat = 0.0
    else:
        log_L0 = (n - n_exceed) * np.log(1 - p_expected) + n_exceed * np.log(p_expected)
        log_L1 = (n - n_exceed) * np.log(1 - p_actual) + n_exceed * np.log(p_actual)
        lr_stat = float(-2 * (log_L0 - log_L1))

    p_value = float(1 - stats.chi2.cdf(lr_stat, 1))

    return BacktestResult(
        n_observations=n,
        n_exceedances=n_exceed,
        expected_exceedances=round(n * p_expected, 1),
        exceedance_rate=round(p_actual, 4),
        kupiec_statistic=round(lr_stat, 4),
        kupiec_p_value=round(p_value, 4),
        kupiec_pass=p_value > 0.05,
    )


def christoffersen_test(
    actual_returns: np.ndarray,
    var_estimates: np.ndarray,
    confidence: float = 0.95,
) -> BacktestResult:
    """Christoffersen independence test: checks whether exceedances cluster."""
    base = kupiec_test(actual_returns, var_estimates, confidence)

    exceedances = (actual_returns < -var_estimates).astype(int)
    n = len(exceedances)

    n00 = n01 = n10 = n11 = 0
    for i in range(1, n):
        prev, curr = exceedances[i - 1], exceedances[i]
        if prev == 0 and curr == 0:
            n00 += 1
        elif prev == 0 and curr == 1:
            n01 += 1
        elif prev == 1 and curr == 0:
            n10 += 1
        else:
            n11 += 1

    p01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0
    p11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
    p_hat = (n01 + n11) / (n00 + n01 + n10 + n11) if n > 1 else 0

    if p_hat == 0 or p_hat == 1 or p01 == 0 or p01 == 1:
        base.christoffersen_statistic = 0.0
        base.christoffersen_p_value = 1.0
        base.christoffersen_pass = True
        return base

    log_L0 = (n00 + n10) * np.log(1 - p_hat) + (n01 + n11) * np.log(p_hat)
    log_L1 = 0.0
    if n00 > 0:
        log_L1 += n00 * np.log(1 - p01)
    if n01 > 0:
        log_L1 += n01 * np.log(p01)
    if n10 > 0 and p11 < 1:
        log_L1 += n10 * np.log(1 - p11)
    if n11 > 0 and p11 > 0:
        log_L1 += n11 * np.log(p11)

    lr_ind = -2 * (log_L0 - log_L1)
    lr_ind = float(abs(lr_ind))
    p_value = float(1 - stats.chi2.cdf(lr_ind, 1))

    base.christoffersen_statistic = round(lr_ind, 4)
    base.christoffersen_p_value = round(p_value, 4)
    base.christoffersen_pass = p_value > 0.05

    return base
