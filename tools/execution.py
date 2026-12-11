from __future__ import annotations

import json
import math

from src.config import settings
from src.models import ExecutionImpactResult, ImpactModel, OrderBook, OrderBookLevel


def _load_orderbook(ticker: str) -> OrderBook:
    path = settings.data_dir / "orderbook" / f"{ticker}.json"
    if not path.exists():
        raise ValueError(f"No orderbook data for {ticker}")
    with open(path) as f:
        raw = json.load(f)
    return OrderBook(
        ticker=raw["ticker"],
        mid_price=raw["mid_price"],
        spread_bps=raw["spread_bps"],
        bids=[OrderBookLevel(**b) for b in raw["bids"]],
        asks=[OrderBookLevel(**a) for a in raw["asks"]],
        avg_daily_volume=raw["avg_daily_volume"],
    )


def _linear_impact(quantity: int, adv: int, mid_price: float) -> float:
    lambda_coeff = 5.0  # bps per 1% of ADV
    participation = quantity / adv
    return lambda_coeff * participation * 100  # convert to bps


def _sqrt_impact(quantity: int, adv: int, daily_vol_bps: float) -> float:
    gamma = 0.3
    participation = quantity / adv
    return daily_vol_bps * gamma * math.sqrt(participation)


def _orderbook_impact(quantity: int, book: OrderBook, side: str) -> float:
    levels = book.asks if side == "buy" else book.bids
    remaining = quantity
    total_cost = 0.0

    for level in levels:
        fill = min(remaining, level.quantity)
        total_cost += fill * level.price
        remaining -= fill
        if remaining <= 0:
            break

    if remaining > 0:
        last_price = levels[-1].price if levels else book.mid_price
        total_cost += remaining * last_price

    vwap = total_cost / quantity
    impact_bps = abs(vwap - book.mid_price) / book.mid_price * 10000
    return impact_bps


def estimate_execution_impact(
    ticker: str,
    side: str,
    quantity: int,
    model: ImpactModel = ImpactModel.LINEAR,
) -> ExecutionImpactResult:
    if side not in ("buy", "sell"):
        raise ValueError(f"side must be 'buy' or 'sell', got '{side}'")
    if quantity <= 0:
        raise ValueError("quantity must be positive")

    book = _load_orderbook(ticker)
    participation = quantity / book.avg_daily_volume

    if model == ImpactModel.LINEAR:
        impact_bps = _linear_impact(quantity, book.avg_daily_volume, book.mid_price)
    elif model == ImpactModel.SQRT:
        daily_vol_bps = book.spread_bps * 50  # rough proxy
        impact_bps = _sqrt_impact(quantity, book.avg_daily_volume, daily_vol_bps)
    else:
        impact_bps = _orderbook_impact(quantity, book, side)

    estimated_cost = book.mid_price * quantity * impact_bps / 10000

    return ExecutionImpactResult(
        ticker=ticker,
        side=side,
        quantity=quantity,
        model=model,
        impact_bps=round(impact_bps, 4),
        estimated_cost=round(estimated_cost, 2),
        participation_rate=round(participation, 6),
        mid_price=book.mid_price,
    )
