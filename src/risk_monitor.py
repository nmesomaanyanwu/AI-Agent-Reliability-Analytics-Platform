"""Real-time risk monitoring and alerting.

Configurable risk limits, event-driven breach detection, and alert dispatch.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class AlertSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
    BREACH = "breach"


class LimitType(Enum):
    VAR_PCT = "var_pct"
    DRAWDOWN_PCT = "drawdown_pct"
    POSITION_CONCENTRATION = "position_concentration"
    SECTOR_CONCENTRATION = "sector_concentration"
    DAILY_LOSS_PCT = "daily_loss_pct"
    VOLATILITY = "volatility"
    CUSTOM = "custom"


@dataclass
class RiskLimit:
    name: str
    limit_type: LimitType
    threshold: float
    severity: AlertSeverity = AlertSeverity.WARNING
    ticker: str | None = None
    enabled: bool = True


@dataclass
class Alert:
    limit: RiskLimit
    current_value: float
    timestamp: float = field(default_factory=time.time)
    message: str = ""
    acknowledged: bool = False

    @property
    def severity(self) -> AlertSeverity:
        return self.limit.severity

    @property
    def breach_pct(self) -> float:
        if self.limit.threshold == 0:
            return 0
        return (self.current_value / self.limit.threshold - 1) * 100


@dataclass
class RiskSnapshot:
    portfolio_id: str
    timestamp: float
    var_pct: float = 0.0
    drawdown_pct: float = 0.0
    daily_pnl_pct: float = 0.0
    volatility: float = 0.0
    positions: dict[str, float] = field(default_factory=dict)
    sector_weights: dict[str, float] = field(default_factory=dict)


AlertHandler = Callable[[Alert], None]


class RiskMonitor:
    """Event-driven risk monitoring with configurable limits."""

    def __init__(self) -> None:
        self._limits: list[RiskLimit] = []
        self._alerts: list[Alert] = []
        self._handlers: list[AlertHandler] = []
        self._snapshots: list[RiskSnapshot] = []
        self._max_snapshots = 1000

    def add_limit(self, limit: RiskLimit) -> None:
        self._limits.append(limit)

    def remove_limit(self, name: str) -> bool:
        before = len(self._limits)
        self._limits = [lim for lim in self._limits if lim.name != name]
        return len(self._limits) < before

    def get_limits(self) -> list[RiskLimit]:
        return list(self._limits)

    def add_handler(self, handler: AlertHandler) -> None:
        self._handlers.append(handler)

    def check(self, snapshot: RiskSnapshot) -> list[Alert]:
        """Check a risk snapshot against all limits and return any breaches."""
        self._snapshots.append(snapshot)
        if len(self._snapshots) > self._max_snapshots:
            self._snapshots = self._snapshots[-self._max_snapshots:]

        new_alerts: list[Alert] = []
        for limit in self._limits:
            if not limit.enabled:
                continue

            value = self._extract_value(limit, snapshot)
            if value is None:
                continue

            if value > limit.threshold:
                alert = Alert(
                    limit=limit,
                    current_value=value,
                    timestamp=snapshot.timestamp,
                    message=(
                        f"{limit.name}: {value:.4f} exceeds limit {limit.threshold:.4f} "
                        f"({limit.severity.value})"
                    ),
                )
                new_alerts.append(alert)
                self._alerts.append(alert)
                for handler in self._handlers:
                    handler(alert)

        return new_alerts

    def _extract_value(self, limit: RiskLimit, snapshot: RiskSnapshot) -> float | None:
        if limit.limit_type == LimitType.VAR_PCT:
            return snapshot.var_pct
        if limit.limit_type == LimitType.DRAWDOWN_PCT:
            return snapshot.drawdown_pct
        if limit.limit_type == LimitType.DAILY_LOSS_PCT:
            return snapshot.daily_pnl_pct
        if limit.limit_type == LimitType.VOLATILITY:
            return snapshot.volatility
        if limit.limit_type == LimitType.POSITION_CONCENTRATION:
            if limit.ticker and limit.ticker in snapshot.positions:
                return snapshot.positions[limit.ticker]
            return max(snapshot.positions.values()) if snapshot.positions else None
        if limit.limit_type == LimitType.SECTOR_CONCENTRATION:
            return max(snapshot.sector_weights.values()) if snapshot.sector_weights else None
        return None

    @property
    def alerts(self) -> list[Alert]:
        return list(self._alerts)

    @property
    def unacknowledged_alerts(self) -> list[Alert]:
        return [a for a in self._alerts if not a.acknowledged]

    def acknowledge_all(self) -> int:
        count = 0
        for alert in self._alerts:
            if not alert.acknowledged:
                alert.acknowledged = True
                count += 1
        return count

    def get_alert_summary(self) -> dict[str, Any]:
        by_severity: dict[str, int] = {}
        for alert in self._alerts:
            sev = alert.severity.value
            by_severity[sev] = by_severity.get(sev, 0) + 1

        return {
            "total_alerts": len(self._alerts),
            "unacknowledged": len(self.unacknowledged_alerts),
            "by_severity": by_severity,
            "active_limits": sum(1 for lim in self._limits if lim.enabled),
        }

    def get_snapshot_history(self, n: int = 100) -> list[RiskSnapshot]:
        return self._snapshots[-n:]


def create_default_limits() -> list[RiskLimit]:
    """Create a standard set of risk limits for a portfolio."""
    return [
        RiskLimit("VaR 95% Limit", LimitType.VAR_PCT, 0.05, AlertSeverity.WARNING),
        RiskLimit("VaR 99% Limit", LimitType.VAR_PCT, 0.08, AlertSeverity.CRITICAL),
        RiskLimit("Max Drawdown", LimitType.DRAWDOWN_PCT, 0.10, AlertSeverity.CRITICAL),
        RiskLimit("Daily Loss Limit", LimitType.DAILY_LOSS_PCT, 0.03, AlertSeverity.BREACH),
        RiskLimit("Position Concentration", LimitType.POSITION_CONCENTRATION, 0.25, AlertSeverity.WARNING),
        RiskLimit("Sector Concentration", LimitType.SECTOR_CONCENTRATION, 0.40, AlertSeverity.WARNING),
        RiskLimit("Volatility Limit", LimitType.VOLATILITY, 0.30, AlertSeverity.WARNING),
    ]
