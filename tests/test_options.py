"""Tests for Black-Scholes options pricing and Greeks."""
from __future__ import annotations

import numpy as np
import pytest

from tools.options import (
    black_scholes_price,
    compute_greeks,
    implied_volatility,
    run_scenario_analysis,
)


class TestBlackScholes:
    def test_call_price_positive(self):
        price = black_scholes_price(100, 100, 1.0, 0.05, 0.20, "call")
        assert price > 0

    def test_put_price_positive(self):
        price = black_scholes_price(100, 100, 1.0, 0.05, 0.20, "put")
        assert price > 0

    def test_put_call_parity(self):
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
        call = black_scholes_price(S, K, T, r, sigma, "call")
        put = black_scholes_price(S, K, T, r, sigma, "put")
        # C - P = S - K * e^(-rT)
        parity_lhs = call - put
        parity_rhs = S - K * np.exp(-r * T)
        assert abs(parity_lhs - parity_rhs) < 1e-6

    def test_deep_itm_call_near_intrinsic(self):
        price = black_scholes_price(200, 100, 0.01, 0.05, 0.20, "call")
        assert abs(price - 100) < 1

    def test_deep_otm_call_near_zero(self):
        price = black_scholes_price(50, 200, 0.01, 0.05, 0.20, "call")
        assert price < 0.01

    def test_expired_call(self):
        itm = black_scholes_price(110, 100, 0, 0.05, 0.20, "call")
        otm = black_scholes_price(90, 100, 0, 0.05, 0.20, "call")
        assert itm == 10
        assert otm == 0

    def test_higher_vol_higher_price(self):
        p_low = black_scholes_price(100, 100, 1.0, 0.05, 0.10, "call")
        p_high = black_scholes_price(100, 100, 1.0, 0.05, 0.40, "call")
        assert p_high > p_low


class TestGreeks:
    def test_call_delta_between_0_1(self):
        g = compute_greeks(100, 100, 1.0, 0.05, 0.20, "call")
        assert 0 < g.delta < 1

    def test_put_delta_between_neg1_0(self):
        g = compute_greeks(100, 100, 1.0, 0.05, 0.20, "put")
        assert -1 < g.delta < 0

    def test_gamma_positive(self):
        g = compute_greeks(100, 100, 1.0, 0.05, 0.20, "call")
        assert g.gamma > 0

    def test_vega_positive(self):
        g = compute_greeks(100, 100, 1.0, 0.05, 0.20, "call")
        assert g.vega > 0

    def test_call_theta_negative(self):
        g = compute_greeks(100, 100, 1.0, 0.05, 0.20, "call")
        assert g.theta < 0  # time decay

    def test_atm_has_highest_gamma(self):
        g_atm = compute_greeks(100, 100, 0.25, 0.05, 0.20, "call")
        g_otm = compute_greeks(80, 100, 0.25, 0.05, 0.20, "call")
        g_itm = compute_greeks(120, 100, 0.25, 0.05, 0.20, "call")
        assert g_atm.gamma > g_otm.gamma
        assert g_atm.gamma > g_itm.gamma

    def test_delta_finite_difference(self):
        """Delta should approximately equal (P(S+h) - P(S-h)) / 2h."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
        h = 0.01
        p_up = black_scholes_price(S + h, K, T, r, sigma, "call")
        p_down = black_scholes_price(S - h, K, T, r, sigma, "call")
        fd_delta = (p_up - p_down) / (2 * h)
        analytic = compute_greeks(S, K, T, r, sigma, "call").delta
        assert abs(fd_delta - analytic) < 1e-4

    def test_gamma_finite_difference(self):
        """Gamma should approximately equal (delta(S+h) - delta(S-h)) / 2h."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
        h = 0.01
        d_up = compute_greeks(S + h, K, T, r, sigma, "call").delta
        d_down = compute_greeks(S - h, K, T, r, sigma, "call").delta
        fd_gamma = (d_up - d_down) / (2 * h)
        analytic = compute_greeks(S, K, T, r, sigma, "call").gamma
        assert abs(fd_gamma - analytic) < 1e-3


class TestImpliedVol:
    def test_recovers_known_vol(self):
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.25
        market_price = black_scholes_price(S, K, T, r, sigma, "call")
        result = implied_volatility(market_price, S, K, T, r, "call")
        assert result.converged
        assert abs(result.implied_vol - sigma) < 1e-4

    def test_put_implied_vol(self):
        S, K, T, r, sigma = 100, 110, 0.5, 0.03, 0.30
        market_price = black_scholes_price(S, K, T, r, sigma, "put")
        result = implied_volatility(market_price, S, K, T, r, "put")
        assert result.converged
        assert abs(result.implied_vol - sigma) < 1e-4

    def test_different_moneyness(self):
        S, T, r = 100, 0.5, 0.05
        for K in [80, 90, 100, 110, 120]:
            sigma = 0.30
            price = black_scholes_price(S, K, T, r, sigma, "call")
            result = implied_volatility(price, S, K, T, r, "call")
            assert result.converged


class TestScenarios:
    def test_scenario_analysis(self):
        result = run_scenario_analysis(100, 100, 1.0, 0.05, 0.20, "call")
        assert result.base_price > 0
        assert len(result.scenarios) > 0

    def test_spot_scenarios(self):
        result = run_scenario_analysis(100, 100, 1.0, 0.05, 0.20, "call")
        spot_scenarios = [s for s in result.scenarios if s["type"] == "spot_shock"]
        assert len(spot_scenarios) >= 4

    def test_vol_scenarios(self):
        result = run_scenario_analysis(100, 100, 1.0, 0.05, 0.20, "call")
        vol_scenarios = [s for s in result.scenarios if s["type"] == "vol_shock"]
        assert len(vol_scenarios) >= 2

    def test_time_decay_scenarios(self):
        result = run_scenario_analysis(100, 100, 1.0, 0.05, 0.20, "call")
        time_scenarios = [s for s in result.scenarios if s["type"] == "time_decay"]
        assert all(s["price_change"] <= 0 for s in time_scenarios)
