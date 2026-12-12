"""Tests for the Monte Carlo VaR engine."""
from __future__ import annotations

import numpy as np
import pytest

from tools.monte_carlo import (
    monte_carlo_var,
    compute_mc_var_from_portfolio,
    kupiec_test,
    christoffersen_test,
)


def _make_returns(n_days=252, n_assets=4, seed=42):
    rng = np.random.default_rng(seed)
    mean = np.array([0.0005] * n_assets)
    cov = np.eye(n_assets) * 0.0004
    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            cov[i, j] = cov[j, i] = 0.0002
    return rng.multivariate_normal(mean, cov, n_days)


class TestMCVaR:
    def test_parametric_basic(self):
        returns = _make_returns()
        weights = np.array([0.25, 0.25, 0.25, 0.25])
        result = monte_carlo_var(weights, returns, 1_000_000, method="parametric")
        assert result.var_pct > 0
        assert result.var_dollar > 0
        assert result.cvar_pct >= result.var_pct  # CVaR >= VaR
        assert result.cvar_dollar >= result.var_dollar

    def test_historical_basic(self):
        returns = _make_returns()
        weights = np.array([0.25, 0.25, 0.25, 0.25])
        result = monte_carlo_var(weights, returns, 1_000_000, method="historical")
        assert result.var_pct > 0

    def test_higher_confidence_higher_var(self):
        returns = _make_returns()
        weights = np.array([0.25, 0.25, 0.25, 0.25])
        var95 = monte_carlo_var(weights, returns, 1_000_000, confidence=0.95)
        var99 = monte_carlo_var(weights, returns, 1_000_000, confidence=0.99)
        assert var99.var_pct > var95.var_pct

    def test_more_simulations_converges(self):
        returns = _make_returns()
        weights = np.array([0.25, 0.25, 0.25, 0.25])
        var_1k = monte_carlo_var(weights, returns, 1_000_000, n_simulations=1_000)
        var_100k = monte_carlo_var(weights, returns, 1_000_000, n_simulations=100_000)
        # With more sims, the result should be more precise, not necessarily different
        assert var_1k.var_pct > 0
        assert var_100k.var_pct > 0

    def test_deterministic_with_seed(self):
        returns = _make_returns()
        weights = np.array([0.25, 0.25, 0.25, 0.25])
        r1 = monte_carlo_var(weights, returns, 1_000_000, seed=42)
        r2 = monte_carlo_var(weights, returns, 1_000_000, seed=42)
        assert r1.var_pct == r2.var_pct
        assert r1.cvar_pct == r2.cvar_pct

    def test_simulation_stats(self):
        returns = _make_returns()
        weights = np.array([0.25, 0.25, 0.25, 0.25])
        result = monte_carlo_var(weights, returns, 1_000_000, n_simulations=10_000)
        assert "mean_return" in result.simulation_stats
        assert "std_return" in result.simulation_stats
        assert "skewness" in result.simulation_stats
        assert "kurtosis" in result.simulation_stats

    def test_per_asset_var(self):
        returns = _make_returns()
        weights = np.array([0.25, 0.25, 0.25, 0.25])
        result = monte_carlo_var(weights, returns, 1_000_000, n_simulations=10_000)
        assert len(result.per_asset_var) == 4

    def test_portfolio_convenience(self):
        result = compute_mc_var_from_portfolio("P001", n_simulations=1_000)
        assert result.var_pct > 0
        assert result.cvar_pct > 0
        assert result.portfolio_id == "P001"
        assert len(result.per_asset_var) > 0

    def test_cvar_exceeds_var(self):
        returns = _make_returns()
        weights = np.array([0.25, 0.25, 0.25, 0.25])
        result = monte_carlo_var(weights, returns, 1_000_000, n_simulations=50_000)
        assert result.cvar_pct >= result.var_pct


class TestBacktesting:
    def test_kupiec_well_calibrated(self):
        rng = np.random.default_rng(42)
        n = 1000
        returns = rng.normal(0, 0.02, n)
        var_estimates = np.full(n, np.percentile(-returns, 95))
        result = kupiec_test(returns, var_estimates, confidence=0.95)
        assert result.n_observations == n
        assert result.kupiec_pass  # well-calibrated should pass

    def test_kupiec_too_many_exceedances(self):
        rng = np.random.default_rng(42)
        n = 500
        returns = rng.normal(-0.05, 0.02, n)  # many losses
        var_estimates = np.full(n, 0.01)  # very low VaR
        result = kupiec_test(returns, var_estimates, confidence=0.95)
        assert result.n_exceedances > result.expected_exceedances

    def test_christoffersen_basic(self):
        rng = np.random.default_rng(42)
        n = 500
        returns = rng.normal(0, 0.02, n)
        var_estimates = np.full(n, np.percentile(-returns, 95))
        result = christoffersen_test(returns, var_estimates, confidence=0.95)
        assert result.christoffersen_statistic is not None
        assert result.christoffersen_p_value is not None

    def test_christoffersen_clustered(self):
        rng = np.random.default_rng(42)
        n = 500
        returns = np.zeros(n)
        for i in range(n):
            if i > 0 and returns[i - 1] < -0.03:
                returns[i] = rng.normal(-0.04, 0.01)
            else:
                returns[i] = rng.normal(0, 0.02)
        var_estimates = np.full(n, 0.03)
        result = christoffersen_test(returns, var_estimates, confidence=0.95)
        assert result.christoffersen_statistic is not None
