"""Tests for all deterministic tools."""
from __future__ import annotations

import pytest

from tools.portfolio import load_portfolio
from tools.market import load_market_snapshot
from tools.var import compute_var
from tools.pnl import compute_pnl_scenario
from tools.execution import estimate_execution_impact
from tools.risk import risk_contribution
from tools.registry import get_tool_executor, TOOL_DEFINITIONS
from src.models import VaRMethod, ImpactModel


class TestLoadPortfolio:
    def test_load_valid_portfolio(self):
        p = load_portfolio("P001")
        assert p.portfolio_id == "P001"
        assert len(p.holdings) > 0
        assert p.total_value > 0

    def test_load_invalid_portfolio(self):
        with pytest.raises(ValueError, match="not found"):
            load_portfolio("NONEXISTENT")

    def test_portfolio_has_instruments(self):
        p = load_portfolio("P001")
        for h in p.holdings:
            assert h.ticker
            assert h.quantity > 0


class TestLoadMarketSnapshot:
    def test_load_all(self):
        snap = load_market_snapshot()
        assert len(snap.tickers) == 10
        assert all(t in snap.latest_prices for t in snap.tickers)

    def test_load_specific_tickers(self):
        snap = load_market_snapshot(["AAPL", "MSFT"])
        assert set(snap.tickers) == {"AAPL", "MSFT"}

    def test_invalid_ticker(self):
        with pytest.raises(ValueError, match="not found"):
            load_market_snapshot(["FAKESYM"])

    def test_returns_matrix_has_data(self):
        snap = load_market_snapshot(["AAPL"])
        assert len(snap.returns_matrix["AAPL"]) == 252


class TestComputeVaR:
    def test_historical_var(self):
        p = load_portfolio("P001")
        tickers = [h.ticker for h in p.holdings]
        snap = load_market_snapshot(tickers)
        result = compute_var(p, snap, 0.95, VaRMethod.HISTORICAL)
        assert result.var_pct > 0
        assert result.var_dollar > 0
        assert result.confidence == 0.95

    def test_parametric_var(self):
        p = load_portfolio("P001")
        tickers = [h.ticker for h in p.holdings]
        snap = load_market_snapshot(tickers)
        result = compute_var(p, snap, 0.95, VaRMethod.PARAMETRIC)
        assert result.var_pct > 0
        assert result.method == VaRMethod.PARAMETRIC

    def test_higher_confidence_gives_higher_var(self):
        p = load_portfolio("P001")
        tickers = [h.ticker for h in p.holdings]
        snap = load_market_snapshot(tickers)
        var_95 = compute_var(p, snap, 0.95)
        var_99 = compute_var(p, snap, 0.99)
        assert var_99.var_dollar > var_95.var_dollar


class TestComputePnL:
    def test_no_shock_zero_pnl(self):
        p = load_portfolio("P001")
        tickers = [h.ticker for h in p.holdings]
        snap = load_market_snapshot(tickers)
        result = compute_pnl_scenario(p, snap, {})
        assert result.total_pnl == 0.0

    def test_negative_shock_negative_pnl(self):
        p = load_portfolio("P001")
        tickers = [h.ticker for h in p.holdings]
        snap = load_market_snapshot(tickers)
        result = compute_pnl_scenario(p, snap, {tickers[0]: -0.03})
        assert result.total_pnl < 0

    def test_positive_shock_positive_pnl(self):
        p = load_portfolio("P001")
        tickers = [h.ticker for h in p.holdings]
        snap = load_market_snapshot(tickers)
        result = compute_pnl_scenario(p, snap, {tickers[0]: 0.05})
        assert result.total_pnl > 0

    def test_all_positions_shocked(self):
        p = load_portfolio("P001")
        tickers = [h.ticker for h in p.holdings]
        snap = load_market_snapshot(tickers)
        shocks = {t: -0.02 for t in tickers}
        result = compute_pnl_scenario(p, snap, shocks)
        assert abs(result.pnl_pct - (-2.0)) < 0.01


class TestExecutionImpact:
    def test_linear_impact(self):
        result = estimate_execution_impact("AAPL", "sell", 5000, ImpactModel.LINEAR)
        assert result.impact_bps > 0
        assert result.estimated_cost > 0
        assert result.participation_rate > 0

    def test_sqrt_impact(self):
        result = estimate_execution_impact("AAPL", "sell", 5000, ImpactModel.SQRT)
        assert result.impact_bps > 0

    def test_orderbook_impact(self):
        result = estimate_execution_impact("AAPL", "sell", 5000, ImpactModel.ORDERBOOK)
        assert result.impact_bps > 0

    def test_invalid_side(self):
        with pytest.raises(ValueError, match="side must be"):
            estimate_execution_impact("AAPL", "short", 5000)

    def test_zero_quantity(self):
        with pytest.raises(ValueError, match="positive"):
            estimate_execution_impact("AAPL", "sell", 0)

    def test_larger_order_more_impact(self):
        small = estimate_execution_impact("AAPL", "sell", 1000, ImpactModel.LINEAR)
        large = estimate_execution_impact("AAPL", "sell", 50000, ImpactModel.LINEAR)
        assert large.impact_bps > small.impact_bps


class TestRiskContribution:
    def test_risk_contribution_basic(self):
        p = load_portfolio("P001")
        tickers = [h.ticker for h in p.holdings]
        snap = load_market_snapshot(tickers)
        result = risk_contribution(p, snap)
        assert result.total_var > 0
        assert len(result.contributions) == len(p.holdings)
        assert 0 < result.diversification_ratio <= 1

    def test_weights_sum_to_one(self):
        p = load_portfolio("P001")
        tickers = [h.ticker for h in p.holdings]
        snap = load_market_snapshot(tickers)
        result = risk_contribution(p, snap)
        total_weight = sum(c.weight for c in result.contributions)
        assert abs(total_weight - 1.0) < 0.001


class TestRegistry:
    def test_all_tools_registered(self):
        executors = get_tool_executor()
        for tool_def in TOOL_DEFINITIONS:
            assert tool_def["name"] in executors

    def test_tool_definitions_have_schemas(self):
        for tool_def in TOOL_DEFINITIONS:
            assert "name" in tool_def
            assert "description" in tool_def
            assert "input_schema" in tool_def
