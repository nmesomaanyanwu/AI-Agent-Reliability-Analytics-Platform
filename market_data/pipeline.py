"""Market data pipeline: ingest → validate → store (Parquet) → query (DuckDB).

Supports incremental ingestion, partitioning by ticker, compressed Parquet storage,
and SQL-based analytical queries via DuckDB.
"""
from __future__ import annotations

import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import structlog

from market_data.provider import MarketDataProvider, PRICE_SCHEMA
from market_data.quality import run_quality_checks, QualityReport

logger = structlog.get_logger()

DEFAULT_STORE = Path(__file__).resolve().parent.parent / "data" / "market_store"


class MarketDataPipeline:
    """Ingest, validate, and store market data in partitioned Parquet files."""

    def __init__(self, store_path: Path = DEFAULT_STORE):
        self.store_path = store_path
        self.store_path.mkdir(parents=True, exist_ok=True)
        self._db = duckdb.connect(":memory:")
        self._register_store()

    def _register_store(self) -> None:
        """Register the Parquet store as a DuckDB view for querying."""
        parquet_glob = str(self.store_path / "**" / "*.parquet")
        try:
            self._db.execute(f"""
                CREATE OR REPLACE VIEW market_prices AS
                SELECT * FROM read_parquet('{parquet_glob}', hive_partitioning=true)
            """)
        except Exception:
            self._db.execute("""
                CREATE OR REPLACE VIEW market_prices AS
                SELECT NULL::DATE as date, NULL::VARCHAR as ticker,
                       NULL::DOUBLE as open, NULL::DOUBLE as high,
                       NULL::DOUBLE as low, NULL::DOUBLE as close,
                       NULL::DOUBLE as adj_close, NULL::BIGINT as volume,
                       NULL::VARCHAR as source
                WHERE false
            """)

    def ingest(
        self,
        provider: MarketDataProvider,
        tickers: list[str],
        start: date,
        end: date,
        batch_size: int = 50,
    ) -> dict[str, Any]:
        """Ingest market data in batches. Idempotent — overwrites existing ticker partitions."""
        t0 = time.monotonic()
        total_rows = 0
        total_tickers = 0
        quality_issues: list[str] = []

        for i in range(0, len(tickers), batch_size):
            batch = tickers[i : i + batch_size]
            logger.info("ingesting_batch", batch_start=i, batch_size=len(batch))

            df = provider.fetch_history(batch, start, end)
            if df.is_empty():
                continue

            report = run_quality_checks(df)
            if report.issues:
                quality_issues.extend(report.issues)
            df = report.cleaned_df

            for ticker in df["ticker"].unique().to_list():
                ticker_df = df.filter(pl.col("ticker") == ticker)
                ticker_df = self._deduplicate(ticker_df)
                self._write_partition(ticker, ticker_df)
                total_rows += len(ticker_df)
                total_tickers += 1

        elapsed = time.monotonic() - t0
        self._register_store()

        stats = {
            "total_rows": total_rows,
            "total_tickers": total_tickers,
            "elapsed_sec": round(elapsed, 2),
            "rows_per_sec": round(total_rows / elapsed) if elapsed > 0 else 0,
            "quality_issues": quality_issues,
            "store_path": str(self.store_path),
        }
        logger.info("ingestion_complete", **stats)
        return stats

    def _deduplicate(self, df: pl.DataFrame) -> pl.DataFrame:
        """Remove duplicate (date, ticker) rows, keeping the latest."""
        return df.unique(subset=["date", "ticker"], keep="last").sort("date")

    def _write_partition(self, ticker: str, df: pl.DataFrame) -> None:
        """Write a single ticker partition as compressed Parquet."""
        ticker_dir = self.store_path / f"ticker={ticker}"
        ticker_dir.mkdir(parents=True, exist_ok=True)
        path = ticker_dir / "data.parquet"

        if path.exists():
            existing = pl.read_parquet(path)
            if "ticker" not in existing.columns:
                existing = existing.with_columns(pl.lit(ticker).alias("ticker"))
            combined = pl.concat([existing, df], how="diagonal_relaxed")
            combined = combined.unique(subset=["date", "ticker"], keep="last").sort("date")
            df = combined

        write_df = df.drop("ticker") if "ticker" in df.columns else df
        write_df.write_parquet(path, compression="zstd", compression_level=3)

    def query(self, sql: str) -> pl.DataFrame:
        """Run a SQL query against the market data store via DuckDB."""
        result = self._db.execute(sql)
        columns = [desc[0] for desc in result.description]
        rows = result.fetchall()
        if not rows:
            return pl.DataFrame(schema={c: pl.Utf8 for c in columns})
        data = {col: [row[i] for row in rows] for i, col in enumerate(columns)}
        return pl.DataFrame(data)

    def get_latest_prices(self, tickers: list[str] | None = None) -> pl.DataFrame:
        """Get the most recent price for each ticker."""
        where = ""
        if tickers:
            ticker_list = ", ".join(f"'{t}'" for t in tickers)
            where = f"WHERE ticker IN ({ticker_list})"
        sql = f"""
            SELECT ticker, date, close, adj_close, volume, source
            FROM market_prices
            {where}
            QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) = 1
            ORDER BY ticker
        """
        return self.query(sql)

    def get_history(
        self,
        tickers: list[str],
        start: date | None = None,
        end: date | None = None,
    ) -> pl.DataFrame:
        """Get historical prices for tickers within a date range."""
        ticker_list = ", ".join(f"'{t}'" for t in tickers)
        conditions = [f"ticker IN ({ticker_list})"]
        if start:
            conditions.append(f"date >= '{start.isoformat()}'")
        if end:
            conditions.append(f"date <= '{end.isoformat()}'")
        where = " AND ".join(conditions)
        return self.query(f"SELECT * FROM market_prices WHERE {where} ORDER BY ticker, date")

    def get_returns(
        self,
        tickers: list[str],
        start: date | None = None,
        end: date | None = None,
    ) -> pl.DataFrame:
        """Compute daily returns from adjusted close prices."""
        history = self.get_history(tickers, start, end)
        if history.is_empty():
            return history

        return history.sort(["ticker", "date"]).with_columns(
            (pl.col("adj_close") / pl.col("adj_close").shift(1).over("ticker") - 1)
            .alias("daily_return")
        ).filter(pl.col("daily_return").is_not_null())

    def get_store_stats(self) -> dict[str, Any]:
        """Get statistics about the data store."""
        try:
            stats = self._db.execute("""
                SELECT
                    COUNT(*) as total_rows,
                    COUNT(DISTINCT ticker) as total_tickers,
                    MIN(date) as earliest_date,
                    MAX(date) as latest_date,
                    COUNT(DISTINCT date) as trading_days
                FROM market_prices
            """).fetchone()
        except Exception:
            return {"total_rows": 0, "total_tickers": 0}

        store_size = sum(f.stat().st_size for f in self.store_path.rglob("*.parquet"))

        return {
            "total_rows": stats[0],
            "total_tickers": stats[1],
            "earliest_date": str(stats[2]) if stats[2] else None,
            "latest_date": str(stats[3]) if stats[3] else None,
            "trading_days": stats[4],
            "store_size_mb": round(store_size / (1024 * 1024), 2),
        }

    def check_freshness(self, max_staleness_days: int = 3) -> dict[str, Any]:
        """Check data freshness and report stale tickers."""
        try:
            result = self._db.execute(f"""
                SELECT ticker, MAX(date) as last_date,
                       CURRENT_DATE - MAX(date) as days_stale
                FROM market_prices
                GROUP BY ticker
                HAVING CURRENT_DATE - MAX(date) > {max_staleness_days}
                ORDER BY days_stale DESC
            """)
            columns = [desc[0] for desc in result.description]
            rows = result.fetchall()
        except Exception:
            return {"stale_tickers": [], "all_fresh": True}

        stale_list = [dict(zip(columns, row)) for row in rows]
        return {
            "stale_tickers": stale_list,
            "all_fresh": len(stale_list) == 0,
            "max_staleness_days": max_staleness_days,
        }
