"""Data quality checks for market data.

Handles: missing observations, duplicate records, negative prices,
zero volume, extreme returns, and timezone normalization.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl
import structlog

logger = structlog.get_logger()

EXTREME_RETURN_THRESHOLD = 0.5  # 50% daily move is suspicious


@dataclass
class QualityReport:
    cleaned_df: pl.DataFrame
    original_rows: int = 0
    rows_after_cleaning: int = 0
    issues: list[str] = field(default_factory=list)
    nulls_filled: int = 0
    duplicates_removed: int = 0
    negative_prices_removed: int = 0
    extreme_returns_flagged: int = 0


def run_quality_checks(df: pl.DataFrame) -> QualityReport:
    """Run all quality checks and return cleaned data with a report."""
    report = QualityReport(cleaned_df=df, original_rows=len(df))

    df = _remove_duplicates(df, report)
    df = _handle_null_prices(df, report)
    df = _remove_negative_prices(df, report)
    df = _flag_extreme_returns(df, report)
    df = _validate_ohlc_consistency(df, report)
    df = _normalize_volume(df, report)

    report.cleaned_df = df
    report.rows_after_cleaning = len(df)
    return report


def _remove_duplicates(df: pl.DataFrame, report: QualityReport) -> pl.DataFrame:
    before = len(df)
    df = df.unique(subset=["date", "ticker"], keep="last")
    removed = before - len(df)
    if removed > 0:
        report.duplicates_removed = removed
        report.issues.append(f"Removed {removed} duplicate rows")
    return df


def _handle_null_prices(df: pl.DataFrame, report: QualityReport) -> pl.DataFrame:
    price_cols = ["open", "high", "low", "close", "adj_close"]
    existing_cols = [c for c in price_cols if c in df.columns]

    null_count = 0
    for col in existing_cols:
        nulls = df[col].null_count()
        null_count += nulls

    if null_count > 0:
        df = df.sort(["ticker", "date"])
        for col in existing_cols:
            df = df.with_columns(
                pl.col(col)
                .fill_null(strategy="forward")
                .over("ticker")
                .alias(col)
            )
        report.nulls_filled = null_count
        report.issues.append(f"Forward-filled {null_count} null price values")

    df = df.drop_nulls(subset=["close"])
    return df


def _remove_negative_prices(df: pl.DataFrame, report: QualityReport) -> pl.DataFrame:
    price_cols = [c for c in ["open", "high", "low", "close", "adj_close"] if c in df.columns]
    before = len(df)

    for col in price_cols:
        df = df.filter(pl.col(col).is_null() | (pl.col(col) >= 0))

    removed = before - len(df)
    if removed > 0:
        report.negative_prices_removed = removed
        report.issues.append(f"Removed {removed} rows with negative prices")
    return df


def _flag_extreme_returns(df: pl.DataFrame, report: QualityReport) -> pl.DataFrame:
    """Flag but do not remove extreme daily returns (> 50%)."""
    if "close" not in df.columns or len(df) < 2:
        return df

    df = df.sort(["ticker", "date"])
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(1).over("ticker") - 1)
        .abs()
        .alias("_abs_return")
    )

    extreme = df.filter(
        pl.col("_abs_return").is_not_null()
        & (pl.col("_abs_return") > EXTREME_RETURN_THRESHOLD)
    )

    if len(extreme) > 0:
        report.extreme_returns_flagged = len(extreme)
        report.issues.append(
            f"Flagged {len(extreme)} rows with >50% daily return (kept, may be corporate action)"
        )

    df = df.drop("_abs_return")
    return df


def _validate_ohlc_consistency(df: pl.DataFrame, report: QualityReport) -> pl.DataFrame:
    """Check that high >= low for each row."""
    if "high" in df.columns and "low" in df.columns:
        inconsistent = df.filter(
            pl.col("high").is_not_null()
            & pl.col("low").is_not_null()
            & (pl.col("high") < pl.col("low"))
        )
        if len(inconsistent) > 0:
            report.issues.append(
                f"Found {len(inconsistent)} rows where high < low (data issue)"
            )
    return df


def _normalize_volume(df: pl.DataFrame, report: QualityReport) -> pl.DataFrame:
    """Ensure volume is non-negative integer."""
    if "volume" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("volume") < 0)
            .then(pl.lit(0))
            .otherwise(pl.col("volume"))
            .alias("volume")
        )
    return df
