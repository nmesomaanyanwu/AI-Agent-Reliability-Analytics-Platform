"""Tests for real-time risk monitoring."""
from __future__ import annotations

import time

import pytest

from src.risk_monitor import (
    AlertSeverity,
    LimitType,
    RiskLimit,
    RiskMonitor,
    RiskSnapshot,
    create_default_limits,
)


def _snapshot(**kwargs) -> RiskSnapshot:
    defaults = dict(portfolio_id="P001", timestamp=time.time(), var_pct=0.02,
                    drawdown_pct=0.03, daily_pnl_pct=0.01, volatility=0.15)
    defaults.update(kwargs)
    return RiskSnapshot(**defaults)


class TestRiskMonitor:
    def test_add_and_get_limits(self):
        mon = RiskMonitor()
        lim = RiskLimit("VaR", LimitType.VAR_PCT, 0.05)
        mon.add_limit(lim)
        assert len(mon.get_limits()) == 1

    def test_no_breach(self):
        mon = RiskMonitor()
        mon.add_limit(RiskLimit("VaR", LimitType.VAR_PCT, 0.05))
        alerts = mon.check(_snapshot(var_pct=0.03))
        assert len(alerts) == 0

    def test_breach_detected(self):
        mon = RiskMonitor()
        mon.add_limit(RiskLimit("VaR", LimitType.VAR_PCT, 0.05, AlertSeverity.CRITICAL))
        alerts = mon.check(_snapshot(var_pct=0.08))
        assert len(alerts) == 1
        assert alerts[0].severity == AlertSeverity.CRITICAL

    def test_multiple_breaches(self):
        mon = RiskMonitor()
        mon.add_limit(RiskLimit("VaR", LimitType.VAR_PCT, 0.05))
        mon.add_limit(RiskLimit("DD", LimitType.DRAWDOWN_PCT, 0.05))
        alerts = mon.check(_snapshot(var_pct=0.08, drawdown_pct=0.07))
        assert len(alerts) == 2

    def test_disabled_limit(self):
        mon = RiskMonitor()
        mon.add_limit(RiskLimit("VaR", LimitType.VAR_PCT, 0.01, enabled=False))
        alerts = mon.check(_snapshot(var_pct=0.08))
        assert len(alerts) == 0

    def test_remove_limit(self):
        mon = RiskMonitor()
        mon.add_limit(RiskLimit("VaR", LimitType.VAR_PCT, 0.05))
        assert mon.remove_limit("VaR")
        assert len(mon.get_limits()) == 0

    def test_position_concentration(self):
        mon = RiskMonitor()
        mon.add_limit(RiskLimit("Concentration", LimitType.POSITION_CONCENTRATION, 0.20))
        alerts = mon.check(_snapshot(positions={"AAPL": 0.30, "MSFT": 0.10}))
        assert len(alerts) == 1

    def test_ticker_specific_concentration(self):
        mon = RiskMonitor()
        mon.add_limit(RiskLimit("AAPL Limit", LimitType.POSITION_CONCENTRATION, 0.20, ticker="AAPL"))
        alerts = mon.check(_snapshot(positions={"AAPL": 0.25, "MSFT": 0.50}))
        assert len(alerts) == 1
        assert alerts[0].current_value == 0.25

    def test_sector_concentration(self):
        mon = RiskMonitor()
        mon.add_limit(RiskLimit("Sector", LimitType.SECTOR_CONCENTRATION, 0.30))
        alerts = mon.check(_snapshot(sector_weights={"Tech": 0.40, "Healthcare": 0.20}))
        assert len(alerts) == 1

    def test_handler_called(self):
        mon = RiskMonitor()
        mon.add_limit(RiskLimit("VaR", LimitType.VAR_PCT, 0.01))
        received = []
        mon.add_handler(lambda a: received.append(a))
        mon.check(_snapshot(var_pct=0.05))
        assert len(received) == 1

    def test_acknowledge_alerts(self):
        mon = RiskMonitor()
        mon.add_limit(RiskLimit("VaR", LimitType.VAR_PCT, 0.01))
        mon.check(_snapshot(var_pct=0.05))
        assert len(mon.unacknowledged_alerts) == 1
        count = mon.acknowledge_all()
        assert count == 1
        assert len(mon.unacknowledged_alerts) == 0

    def test_alert_summary(self):
        mon = RiskMonitor()
        mon.add_limit(RiskLimit("VaR", LimitType.VAR_PCT, 0.01, AlertSeverity.WARNING))
        mon.add_limit(RiskLimit("DD", LimitType.DRAWDOWN_PCT, 0.01, AlertSeverity.CRITICAL))
        mon.check(_snapshot(var_pct=0.05, drawdown_pct=0.05))
        summary = mon.get_alert_summary()
        assert summary["total_alerts"] == 2
        assert summary["by_severity"]["warning"] == 1
        assert summary["by_severity"]["critical"] == 1

    def test_snapshot_history(self):
        mon = RiskMonitor()
        for i in range(5):
            mon.check(_snapshot(var_pct=i * 0.01))
        assert len(mon.get_snapshot_history()) == 5

    def test_breach_pct(self):
        mon = RiskMonitor()
        mon.add_limit(RiskLimit("VaR", LimitType.VAR_PCT, 0.05))
        alerts = mon.check(_snapshot(var_pct=0.10))
        assert abs(alerts[0].breach_pct - 100.0) < 0.01  # 100% over limit

    def test_default_limits(self):
        limits = create_default_limits()
        assert len(limits) >= 5
        types = {lim.limit_type for lim in limits}
        assert LimitType.VAR_PCT in types
        assert LimitType.DRAWDOWN_PCT in types
