from __future__ import annotations

import pandas as pd

from src.config import settings
from src.models import MarketSnapshot


def load_market_snapshot(tickers: list[str] | None = None) -> MarketSnapshot:
    df = pd.read_csv(settings.data_dir / "market_snapshot.csv")

    if tickers:
        df = df[df["ticker"].isin(tickers)]
        missing = set(tickers) - set(df["ticker"].unique())
        if missing:
            raise ValueError(f"Tickers not found in market data: {missing}")

    all_tickers = sorted(df["ticker"].unique().tolist())
    latest = df.sort_values("date").groupby("ticker").last()["price"].to_dict()

    returns_matrix: dict[str, list[float]] = {}
    for ticker in all_tickers:
        ticker_df = df[df["ticker"] == ticker].sort_values("date")
        returns_matrix[ticker] = ticker_df["daily_return"].tolist()

    return MarketSnapshot(
        tickers=all_tickers,
        latest_prices=latest,
        returns_matrix=returns_matrix,
    )
