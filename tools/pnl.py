from __future__ import annotations

from src.models import MarketSnapshot, PnLResult, PnLScenario, Portfolio, PositionPnL


def compute_pnl_scenario(
    portfolio: Portfolio,
    snapshot: MarketSnapshot,
    shocks: dict[str, float],
) -> PnLResult:
    scenario = PnLScenario(shocks=shocks)
    position_pnls = []
    total_pnl = 0.0

    for holding in portfolio.holdings:
        current_price = snapshot.latest_prices[holding.ticker]
        shock = shocks.get(holding.ticker, 0.0)
        shocked_price = current_price * (1 + shock)
        pnl = holding.quantity * (shocked_price - current_price)
        total_pnl += pnl
        position_pnls.append(PositionPnL(
            ticker=holding.ticker,
            quantity=holding.quantity,
            current_price=round(current_price, 2),
            shocked_price=round(shocked_price, 2),
            pnl=round(pnl, 2),
        ))

    pnl_pct = (total_pnl / portfolio.total_value) * 100 if portfolio.total_value else 0.0

    return PnLResult(
        portfolio_id=portfolio.portfolio_id,
        scenario=scenario,
        position_pnls=position_pnls,
        total_pnl=round(total_pnl, 2),
        pnl_pct=round(pnl_pct, 4),
        portfolio_value=portfolio.total_value,
    )
