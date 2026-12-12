"""Portfolio optimization: mean-variance, risk parity, efficient frontier.

Uses scipy.optimize for constrained optimization and numpy for linear algebra.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize


@dataclass
class OptimizationResult:
    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe_ratio: float
    method: str


@dataclass
class EfficientFrontierResult:
    portfolios: list[OptimizationResult]
    min_variance: OptimizationResult
    max_sharpe: OptimizationResult


def mean_variance_optimize(
    tickers: list[str],
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    risk_free_rate: float = 0.0,
    target_return: float | None = None,
    max_weight: float = 1.0,
    min_weight: float = 0.0,
) -> OptimizationResult:
    """Mean-variance optimization (Markowitz)."""
    n = len(tickers)

    def neg_sharpe(w: np.ndarray) -> float:
        ret = w @ expected_returns
        vol = np.sqrt(w @ cov_matrix @ w)
        if vol < 1e-10:
            return 0
        return -(ret - risk_free_rate) / vol

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if target_return is not None:
        constraints.append({
            "type": "eq",
            "fun": lambda w, tr=target_return: w @ expected_returns - tr,
        })

    bounds = [(min_weight, max_weight)] * n
    x0 = np.ones(n) / n

    result = minimize(neg_sharpe, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    w = result.x

    ret = float(w @ expected_returns)
    vol = float(np.sqrt(w @ cov_matrix @ w))
    sharpe = (ret - risk_free_rate) / vol if vol > 1e-10 else 0

    return OptimizationResult(
        weights={t: round(float(wi), 6) for t, wi in zip(tickers, w)},
        expected_return=round(ret, 6),
        volatility=round(vol, 6),
        sharpe_ratio=round(sharpe, 4),
        method="mean_variance",
    )


def min_variance_portfolio(
    tickers: list[str],
    cov_matrix: np.ndarray,
    max_weight: float = 1.0,
    min_weight: float = 0.0,
) -> OptimizationResult:
    """Global minimum variance portfolio."""
    n = len(tickers)

    def portfolio_vol(w: np.ndarray) -> float:
        return float(np.sqrt(w @ cov_matrix @ w))

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(min_weight, max_weight)] * n
    x0 = np.ones(n) / n

    result = minimize(portfolio_vol, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    w = result.x

    vol = float(np.sqrt(w @ cov_matrix @ w))
    expected_returns = np.zeros(n)
    ret = float(w @ expected_returns)

    return OptimizationResult(
        weights={t: round(float(wi), 6) for t, wi in zip(tickers, w)},
        expected_return=round(ret, 6),
        volatility=round(vol, 6),
        sharpe_ratio=0.0,
        method="min_variance",
    )


def risk_parity_optimize(
    tickers: list[str],
    cov_matrix: np.ndarray,
) -> OptimizationResult:
    """Risk parity: equalize risk contributions across assets."""
    n = len(tickers)

    def risk_parity_obj(w: np.ndarray) -> float:
        port_vol = np.sqrt(w @ cov_matrix @ w)
        if port_vol < 1e-10:
            return 0
        marginal = cov_matrix @ w
        risk_contrib = w * marginal / port_vol
        target = port_vol / n
        return float(np.sum((risk_contrib - target) ** 2))

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.001, 1.0)] * n
    x0 = np.ones(n) / n

    result = minimize(risk_parity_obj, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    w = result.x

    vol = float(np.sqrt(w @ cov_matrix @ w))

    return OptimizationResult(
        weights={t: round(float(wi), 6) for t, wi in zip(tickers, w)},
        expected_return=0.0,
        volatility=round(vol, 6),
        sharpe_ratio=0.0,
        method="risk_parity",
    )


def efficient_frontier(
    tickers: list[str],
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    risk_free_rate: float = 0.0,
    n_points: int = 20,
    max_weight: float = 1.0,
    min_weight: float = 0.0,
) -> EfficientFrontierResult:
    """Compute the efficient frontier."""
    min_var = min_variance_portfolio(tickers, cov_matrix, max_weight, min_weight)

    max_sharpe = mean_variance_optimize(
        tickers, expected_returns, cov_matrix, risk_free_rate,
        max_weight=max_weight, min_weight=min_weight,
    )

    min_ret = min(expected_returns)
    max_ret = max(expected_returns)
    targets = np.linspace(max(min_ret, 0), max_ret * 0.95, n_points)

    portfolios = []
    for target in targets:
        try:
            port = mean_variance_optimize(
                tickers, expected_returns, cov_matrix, risk_free_rate,
                target_return=float(target),
                max_weight=max_weight, min_weight=min_weight,
            )
            portfolios.append(port)
        except Exception:
            continue

    return EfficientFrontierResult(
        portfolios=portfolios,
        min_variance=min_var,
        max_sharpe=max_sharpe,
    )
