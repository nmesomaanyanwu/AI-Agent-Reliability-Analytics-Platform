"""Tests for portfolio optimization."""
from __future__ import annotations

import numpy as np
import pytest

from tools.optimizer import (
    efficient_frontier,
    mean_variance_optimize,
    min_variance_portfolio,
    risk_parity_optimize,
)

TICKERS = ["AAPL", "MSFT", "GOOG"]
RETURNS = np.array([0.12, 0.10, 0.08])
COV = np.array([
    [0.04, 0.006, 0.002],
    [0.006, 0.09, 0.009],
    [0.002, 0.009, 0.01],
])


class TestMeanVariance:
    def test_weights_sum_to_one(self):
        result = mean_variance_optimize(TICKERS, RETURNS, COV)
        assert abs(sum(result.weights.values()) - 1.0) < 1e-4

    def test_positive_sharpe(self):
        result = mean_variance_optimize(TICKERS, RETURNS, COV)
        assert result.sharpe_ratio > 0

    def test_max_weight_constraint(self):
        result = mean_variance_optimize(TICKERS, RETURNS, COV, max_weight=0.5)
        for w in result.weights.values():
            assert w <= 0.5 + 1e-4

    def test_target_return(self):
        result = mean_variance_optimize(TICKERS, RETURNS, COV, target_return=0.09)
        assert abs(result.expected_return - 0.09) < 0.01

    def test_all_tickers_present(self):
        result = mean_variance_optimize(TICKERS, RETURNS, COV)
        assert set(result.weights.keys()) == set(TICKERS)


class TestMinVariance:
    def test_weights_sum_to_one(self):
        result = min_variance_portfolio(TICKERS, COV)
        assert abs(sum(result.weights.values()) - 1.0) < 1e-4

    def test_lower_vol_than_equal_weight(self):
        result = min_variance_portfolio(TICKERS, COV)
        eq_w = np.ones(3) / 3
        eq_vol = float(np.sqrt(eq_w @ COV @ eq_w))
        assert result.volatility <= eq_vol + 1e-4


class TestRiskParity:
    def test_weights_sum_to_one(self):
        result = risk_parity_optimize(TICKERS, COV)
        assert abs(sum(result.weights.values()) - 1.0) < 1e-4

    def test_risk_contributions_roughly_equal(self):
        result = risk_parity_optimize(TICKERS, COV)
        w = np.array([result.weights[t] for t in TICKERS])
        port_vol = np.sqrt(w @ COV @ w)
        marginal = COV @ w
        risk_contrib = w * marginal / port_vol
        assert np.std(risk_contrib) / np.mean(risk_contrib) < 0.15

    def test_positive_weights(self):
        result = risk_parity_optimize(TICKERS, COV)
        for w in result.weights.values():
            assert w > 0


class TestEfficientFrontier:
    def test_returns_multiple_portfolios(self):
        result = efficient_frontier(TICKERS, RETURNS, COV, n_points=10)
        assert len(result.portfolios) >= 3

    def test_min_variance_included(self):
        result = efficient_frontier(TICKERS, RETURNS, COV)
        assert result.min_variance is not None
        assert result.min_variance.volatility > 0

    def test_max_sharpe_included(self):
        result = efficient_frontier(TICKERS, RETURNS, COV)
        assert result.max_sharpe is not None
        assert result.max_sharpe.sharpe_ratio > 0
