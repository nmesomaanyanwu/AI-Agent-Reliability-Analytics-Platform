"""Market data provider abstraction.

Supports multiple backends (yfinance, CSV, synthetic) behind a common interface.
Each provider returns Polars DataFrames with a consistent schema:
  date: Date, ticker: Utf8, open: Float64, high: Float64, low: Float64,
  close: Float64, adj_close: Float64, volume: Int64, source: Utf8
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import structlog

logger = structlog.get_logger()

PRICE_SCHEMA = {
    "date": pl.Date,
    "ticker": pl.Utf8,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "adj_close": pl.Float64,
    "volume": pl.Int64,
    "source": pl.Utf8,
}


class MarketDataProvider(ABC):
    """Base class for market data providers."""

    @abstractmethod
    def fetch_history(
        self,
        tickers: list[str],
        start: date,
        end: date,
    ) -> pl.DataFrame:
        """Fetch historical OHLCV data for the given tickers and date range."""
        ...

    @abstractmethod
    def name(self) -> str:
        ...


class YFinanceProvider(MarketDataProvider):
    """Real market data via yfinance (free, no API key)."""

    def __init__(self, rate_limit_pause: float = 0.1, max_retries: int = 3):
        self._rate_limit_pause = rate_limit_pause
        self._max_retries = max_retries

    def name(self) -> str:
        return "yfinance"

    def fetch_history(
        self,
        tickers: list[str],
        start: date,
        end: date,
    ) -> pl.DataFrame:
        import yfinance as yf

        all_frames: list[pl.DataFrame] = []
        end_str = end.isoformat()
        start_str = start.isoformat()

        for ticker in tickers:
            for attempt in range(1, self._max_retries + 1):
                try:
                    t0 = time.monotonic()
                    obj = yf.Ticker(ticker)
                    pdf = obj.history(start=start_str, end=end_str, auto_adjust=False)
                    elapsed = time.monotonic() - t0

                    if pdf.empty:
                        logger.warning("yfinance_empty", ticker=ticker)
                        break

                    pdf = pdf.reset_index()
                    pdf = pdf.rename(columns={
                        "Date": "date",
                        "Open": "open",
                        "High": "high",
                        "Low": "low",
                        "Close": "close",
                        "Adj Close": "adj_close",
                        "Volume": "volume",
                    })

                    cols_needed = ["date", "open", "high", "low", "close", "adj_close", "volume"]
                    available = [c for c in cols_needed if c in pdf.columns]
                    pdf = pdf[available]
                    pdf["ticker"] = ticker
                    pdf["source"] = "yfinance"

                    if hasattr(pdf["date"].dtype, "tz"):
                        pdf["date"] = pdf["date"].dt.tz_localize(None)
                    pdf["date"] = pdf["date"].dt.date

                    frame = pl.from_pandas(pdf)
                    frame = frame.cast({"volume": pl.Int64})
                    all_frames.append(frame)

                    logger.info(
                        "yfinance_fetched",
                        ticker=ticker,
                        rows=len(frame),
                        elapsed_ms=round(elapsed * 1000),
                    )
                    break

                except Exception as e:
                    logger.warning(
                        "yfinance_retry",
                        ticker=ticker,
                        attempt=attempt,
                        error=str(e),
                    )
                    if attempt < self._max_retries:
                        time.sleep(self._rate_limit_pause * attempt)

            time.sleep(self._rate_limit_pause)

        if not all_frames:
            return pl.DataFrame(schema=PRICE_SCHEMA)

        result = pl.concat(all_frames, how="diagonal_relaxed")
        return _enforce_schema(result)


class CSVProvider(MarketDataProvider):
    """Load data from the existing synthetic CSV (backwards compatibility)."""

    def __init__(self, csv_path: Path):
        self._path = csv_path

    def name(self) -> str:
        return "csv_synthetic"

    def fetch_history(
        self,
        tickers: list[str],
        start: date,
        end: date,
    ) -> pl.DataFrame:
        pdf = pl.read_csv(self._path)

        if "date" in pdf.columns:
            pdf = pdf.with_columns(pl.col("date").str.to_date())
        if "ticker" in pdf.columns:
            pdf = pdf.filter(pl.col("ticker").is_in(tickers))
            pdf = pdf.filter(
                (pl.col("date") >= start) & (pl.col("date") <= end)
            )

        for col in PRICE_SCHEMA:
            if col not in pdf.columns:
                if PRICE_SCHEMA[col] == pl.Float64:
                    pdf = pdf.with_columns(pl.lit(None).cast(pl.Float64).alias(col))
                elif PRICE_SCHEMA[col] == pl.Int64:
                    pdf = pdf.with_columns(pl.lit(None).cast(pl.Int64).alias(col))
                elif PRICE_SCHEMA[col] == pl.Utf8:
                    pdf = pdf.with_columns(pl.lit("csv_synthetic").alias(col))

        pdf = pdf.with_columns(pl.lit("csv_synthetic").alias("source"))
        return _enforce_schema(pdf)


def _enforce_schema(df: pl.DataFrame) -> pl.DataFrame:
    """Ensure consistent column order and types."""
    for col, dtype in PRICE_SCHEMA.items():
        if col not in df.columns:
            df = df.with_columns(pl.lit(None).cast(dtype).alias(col))
    return df.select(list(PRICE_SCHEMA.keys()))


def get_provider(name: str = "yfinance", **kwargs: Any) -> MarketDataProvider:
    if name == "yfinance":
        return YFinanceProvider(**kwargs)
    elif name == "csv":
        return CSVProvider(**kwargs)
    raise ValueError(f"Unknown market data provider: {name}")
