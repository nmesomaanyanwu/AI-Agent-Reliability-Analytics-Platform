"""Bridge between the new market data pipeline and the existing agent tools.

Provides drop-in replacements for load_market_snapshot and load_portfolio
that use real Parquet-stored data when available, falling back to CSV.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import structlog

from src.config import settings
from src.models import Instrument, MarketSnapshot, Portfolio

logger = structlog.get_logger()


def _get_pipeline():
    """Lazy-load the pipeline to avoid circular imports and startup cost."""
    from market_data.pipeline import MarketDataPipeline
    store_path = settings.data_dir / "market_store"
    if store_path.exists() and any(store_path.rglob("*.parquet")):
        return MarketDataPipeline(store_path)
    return None


def load_market_snapshot_real(tickers: list[str] | None = None) -> MarketSnapshot:
    """Load market snapshot from real Parquet data, falling back to CSV."""
    pipeline = _get_pipeline()
    if pipeline is None:
        from tools.market import load_market_snapshot
        return load_market_snapshot(tickers)

    stats = pipeline.get_store_stats()
    if stats["total_rows"] == 0:
        from tools.market import load_market_snapshot
        return load_market_snapshot(tickers)

    if tickers is None:
        latest = pipeline.get_latest_prices()
        tickers = latest["ticker"].to_list()
    else:
        latest = pipeline.get_latest_prices(tickers)
        found = set(latest["ticker"].to_list())
        missing = set(tickers) - found
        if missing:
            logger.warning("tickers_not_in_store", missing=list(missing))

    latest_prices = dict(zip(
        latest["ticker"].to_list(),
        latest["close"].to_list(),
    ))

    end = date.today()
    start = end - timedelta(days=settings.var_lookback_days + 30)
    returns_df = pipeline.get_returns(tickers, start, end)

    returns_matrix: dict[str, list[float]] = {}
    for ticker in tickers:
        ticker_returns = returns_df.filter(
            returns_df["ticker"] == ticker
        )["daily_return"].to_list()

        if len(ticker_returns) < 10:
            logger.warning("insufficient_history", ticker=ticker, days=len(ticker_returns))
            continue
        returns_matrix[ticker] = ticker_returns

    available_tickers = sorted(returns_matrix.keys())

    return MarketSnapshot(
        tickers=available_tickers,
        latest_prices={t: latest_prices[t] for t in available_tickers if t in latest_prices},
        returns_matrix=returns_matrix,
    )


def load_portfolio_real(portfolio_id: str) -> Portfolio:
    """Load portfolio using real market prices when available."""
    import pandas as pd

    df = pd.read_csv(settings.data_dir / "portfolios.csv")
    df_p = df[df["portfolio_id"] == portfolio_id]
    if df_p.empty:
        raise ValueError(f"Portfolio {portfolio_id} not found")

    pipeline = _get_pipeline()
    if pipeline is not None:
        tickers = df_p["ticker"].tolist()
        latest = pipeline.get_latest_prices(tickers)
        if not latest.is_empty():
            price_map = dict(zip(
                latest["ticker"].to_list(),
                latest["close"].to_list(),
            ))
        else:
            price_map = {}
    else:
        price_map = {}

    if not price_map:
        snapshot = pd.read_csv(settings.data_dir / "market_snapshot.csv")
        price_map = snapshot.sort_values("date").groupby("ticker").last()["price"].to_dict()

    holdings = []
    total_value = 0.0
    for _, row in df_p.iterrows():
        inst = Instrument(
            ticker=row["ticker"],
            name=row["name"],
            sector=row["sector"],
            quantity=int(row["quantity"]),
            avg_cost=float(row["avg_cost"]),
        )
        holdings.append(inst)
        price = price_map.get(inst.ticker, inst.avg_cost)
        total_value += inst.quantity * price

    return Portfolio(
        portfolio_id=portfolio_id,
        holdings=holdings,
        total_value=round(total_value, 2),
    )
