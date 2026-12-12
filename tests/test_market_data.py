"""Tests for the market data pipeline (no API calls — uses synthetic data)."""
from __future__ import annotations

import tempfile
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from market_data.pipeline import MarketDataPipeline
from market_data.provider import CSVProvider, MarketDataProvider, PRICE_SCHEMA
from market_data.quality import run_quality_checks, QualityReport
from market_data.universe import get_core_universe, get_full_universe, get_minimal_universe


class FakeProvider(MarketDataProvider):
    """In-memory provider for testing."""

    def __init__(self, data: pl.DataFrame):
        self._data = data

    def name(self) -> str:
        return "fake"

    def fetch_history(self, tickers: list[str], start: date, end: date) -> pl.DataFrame:
        df = self._data.filter(pl.col("ticker").is_in(tickers))
        df = df.filter((pl.col("date") >= start) & (pl.col("date") <= end))
        return df


def _make_test_data(
    tickers: list[str] = ("AAPL", "MSFT"),
    days: int = 252,
    start_date: date = date(2024, 1, 2),
) -> pl.DataFrame:
    """Generate synthetic test data with the pipeline schema."""
    import numpy as np
    rng = np.random.default_rng(42)
    rows = []
    for ticker in tickers:
        price = 100.0 + rng.uniform(-20, 20)
        for d in range(days):
            dt = date.fromordinal(start_date.toordinal() + d)
            ret = rng.normal(0.0005, 0.02)
            price *= (1 + ret)
            rows.append({
                "date": dt,
                "ticker": ticker,
                "open": round(price * (1 + rng.uniform(-0.01, 0.01)), 2),
                "high": round(price * (1 + abs(rng.normal(0, 0.01))), 2),
                "low": round(price * (1 - abs(rng.normal(0, 0.01))), 2),
                "close": round(price, 2),
                "adj_close": round(price, 2),
                "volume": int(rng.integers(1_000_000, 50_000_000)),
                "source": "test",
            })
    return pl.DataFrame(rows, schema=PRICE_SCHEMA)


class TestPipeline:
    def test_ingest_and_query(self):
        data = _make_test_data()
        provider = FakeProvider(data)
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline = MarketDataPipeline(Path(tmpdir))
            stats = pipeline.ingest(
                provider, ["AAPL", "MSFT"],
                date(2024, 1, 2), date(2025, 1, 2),
            )
            assert stats["total_rows"] > 0
            assert stats["total_tickers"] == 2
            assert stats["rows_per_sec"] > 0

    def test_get_latest_prices(self):
        data = _make_test_data()
        provider = FakeProvider(data)
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline = MarketDataPipeline(Path(tmpdir))
            pipeline.ingest(provider, ["AAPL", "MSFT"], date(2024, 1, 2), date(2025, 1, 2))
            latest = pipeline.get_latest_prices(["AAPL"])
            assert len(latest) == 1
            assert latest["ticker"][0] == "AAPL"
            assert latest["close"][0] > 0

    def test_get_returns(self):
        data = _make_test_data()
        provider = FakeProvider(data)
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline = MarketDataPipeline(Path(tmpdir))
            pipeline.ingest(provider, ["AAPL", "MSFT"], date(2024, 1, 2), date(2025, 1, 2))
            returns = pipeline.get_returns(["AAPL"])
            assert "daily_return" in returns.columns
            assert len(returns) > 100

    def test_idempotent_ingest(self):
        data = _make_test_data(days=50)
        provider = FakeProvider(data)
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline = MarketDataPipeline(Path(tmpdir))
            stats1 = pipeline.ingest(provider, ["AAPL"], date(2024, 1, 2), date(2025, 1, 2))
            stats2 = pipeline.ingest(provider, ["AAPL"], date(2024, 1, 2), date(2025, 1, 2))
            assert stats1["total_rows"] == stats2["total_rows"]

    def test_store_stats(self):
        data = _make_test_data()
        provider = FakeProvider(data)
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline = MarketDataPipeline(Path(tmpdir))
            pipeline.ingest(provider, ["AAPL", "MSFT"], date(2024, 1, 2), date(2025, 1, 2))
            stats = pipeline.get_store_stats()
            assert stats["total_rows"] > 0
            assert stats["total_tickers"] == 2
            assert stats["store_size_mb"] > 0

    def test_duckdb_sql_query(self):
        data = _make_test_data()
        provider = FakeProvider(data)
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline = MarketDataPipeline(Path(tmpdir))
            pipeline.ingest(provider, ["AAPL", "MSFT"], date(2024, 1, 2), date(2025, 1, 2))
            result = pipeline.query("SELECT COUNT(*) as cnt FROM market_prices")
            assert result["cnt"][0] > 0

    def test_freshness_check(self):
        data = _make_test_data(days=10, start_date=date(2020, 1, 2))
        provider = FakeProvider(data)
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline = MarketDataPipeline(Path(tmpdir))
            pipeline.ingest(provider, ["AAPL"], date(2020, 1, 2), date(2020, 2, 1))
            result = pipeline.check_freshness(max_staleness_days=3)
            assert not result["all_fresh"]

    def test_partitioned_storage(self):
        data = _make_test_data(tickers=["AAPL", "MSFT", "GOOGL"], days=10)
        provider = FakeProvider(data)
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline = MarketDataPipeline(Path(tmpdir))
            pipeline.ingest(
                provider, ["AAPL", "MSFT", "GOOGL"],
                date(2024, 1, 2), date(2025, 1, 2),
            )
            parquet_files = list(Path(tmpdir).rglob("*.parquet"))
            assert len(parquet_files) == 3


class TestQuality:
    def test_duplicate_removal(self):
        rows = [
            {"date": date(2024, 1, 2), "ticker": "AAPL", "open": 100.0, "high": 101.0,
             "low": 99.0, "close": 100.5, "adj_close": 100.5, "volume": 1000000, "source": "t"},
            {"date": date(2024, 1, 2), "ticker": "AAPL", "open": 100.0, "high": 101.0,
             "low": 99.0, "close": 101.0, "adj_close": 101.0, "volume": 1000000, "source": "t"},
        ]
        df = pl.DataFrame(rows, schema=PRICE_SCHEMA)
        report = run_quality_checks(df)
        assert report.duplicates_removed == 1
        assert len(report.cleaned_df) == 1

    def test_negative_price_removal(self):
        rows = [
            {"date": date(2024, 1, 2), "ticker": "X", "open": 100.0, "high": 101.0,
             "low": 99.0, "close": -5.0, "adj_close": -5.0, "volume": 100, "source": "t"},
            {"date": date(2024, 1, 3), "ticker": "X", "open": 100.0, "high": 101.0,
             "low": 99.0, "close": 100.0, "adj_close": 100.0, "volume": 100, "source": "t"},
        ]
        df = pl.DataFrame(rows, schema=PRICE_SCHEMA)
        report = run_quality_checks(df)
        assert report.negative_prices_removed == 1

    def test_extreme_return_flagging(self):
        rows = [
            {"date": date(2024, 1, 2), "ticker": "X", "open": 100.0, "high": 101.0,
             "low": 99.0, "close": 100.0, "adj_close": 100.0, "volume": 100, "source": "t"},
            {"date": date(2024, 1, 3), "ticker": "X", "open": 200.0, "high": 201.0,
             "low": 199.0, "close": 200.0, "adj_close": 200.0, "volume": 100, "source": "t"},
        ]
        df = pl.DataFrame(rows, schema=PRICE_SCHEMA)
        report = run_quality_checks(df)
        assert report.extreme_returns_flagged > 0
        assert len(report.cleaned_df) == 2  # flagged but kept

    def test_null_handling(self):
        rows = [
            {"date": date(2024, 1, 2), "ticker": "X", "open": 100.0, "high": 101.0,
             "low": 99.0, "close": 100.0, "adj_close": 100.0, "volume": 100, "source": "t"},
            {"date": date(2024, 1, 3), "ticker": "X", "open": None, "high": None,
             "low": None, "close": None, "adj_close": None, "volume": 100, "source": "t"},
            {"date": date(2024, 1, 4), "ticker": "X", "open": 102.0, "high": 103.0,
             "low": 101.0, "close": 102.0, "adj_close": 102.0, "volume": 100, "source": "t"},
        ]
        df = pl.DataFrame(rows, schema=PRICE_SCHEMA)
        report = run_quality_checks(df)
        assert report.nulls_filled > 0


class TestUniverse:
    def test_minimal_matches_existing(self):
        minimal = get_minimal_universe()
        assert "AAPL" in minimal
        assert "JPM" in minimal
        assert len(minimal) == 10

    def test_core_larger_than_minimal(self):
        assert len(get_core_universe()) > len(get_minimal_universe())

    def test_full_larger_than_core(self):
        assert len(get_full_universe()) > len(get_core_universe())

    def test_no_duplicates(self):
        full = get_full_universe()
        assert len(full) == len(set(full))
