"""Benchmarks: Polars vs Pandas, CSV vs Parquet, query latency, compression."""
from __future__ import annotations

import gc
import os
import platform
import time
from datetime import date
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger()


def benchmark_all(store_path: Path, csv_path: Path | None = None) -> dict[str, Any]:
    """Run all benchmarks and return structured results."""
    results: dict[str, Any] = {
        "hardware": _get_hardware_info(),
        "timestamp": date.today().isoformat(),
    }

    parquet_files = list(store_path.rglob("*.parquet"))
    if not parquet_files:
        logger.warning("no_parquet_files", path=str(store_path))
        return results

    results["read_benchmarks"] = benchmark_read_formats(store_path, csv_path)
    results["query_benchmarks"] = benchmark_queries(store_path)
    results["storage"] = benchmark_storage(store_path, csv_path)
    results["memory"] = benchmark_memory(store_path)

    return results


def benchmark_read_formats(
    store_path: Path, csv_path: Path | None = None
) -> dict[str, Any]:
    """Compare read performance: Polars Parquet vs Pandas Parquet vs CSV."""
    import polars as pl

    parquet_glob = str(store_path / "**" / "*.parquet")
    results: dict[str, Any] = {}

    gc.collect()
    t0 = time.perf_counter()
    df_polars = pl.read_parquet(parquet_glob, hive_partitioning=True)
    polars_parquet_time = time.perf_counter() - t0
    polars_rows = len(df_polars)
    results["polars_parquet"] = {
        "time_sec": round(polars_parquet_time, 4),
        "rows": polars_rows,
        "rows_per_sec": round(polars_rows / polars_parquet_time) if polars_parquet_time > 0 else 0,
    }

    gc.collect()
    t0 = time.perf_counter()
    df_polars_lazy = pl.scan_parquet(parquet_glob, hive_partitioning=True).collect()
    polars_lazy_time = time.perf_counter() - t0
    results["polars_lazy_parquet"] = {
        "time_sec": round(polars_lazy_time, 4),
        "rows": len(df_polars_lazy),
        "rows_per_sec": round(polars_rows / polars_lazy_time) if polars_lazy_time > 0 else 0,
    }

    try:
        import pandas as pd
        gc.collect()
        t0 = time.perf_counter()
        df_pandas = pd.read_parquet(store_path, engine="pyarrow")
        pandas_parquet_time = time.perf_counter() - t0
        results["pandas_parquet"] = {
            "time_sec": round(pandas_parquet_time, 4),
            "rows": len(df_pandas),
            "rows_per_sec": round(len(df_pandas) / pandas_parquet_time) if pandas_parquet_time > 0 else 0,
        }
    except Exception as e:
        results["pandas_parquet"] = {"error": str(e)}

    if csv_path and csv_path.exists():
        gc.collect()
        t0 = time.perf_counter()
        df_csv = pl.read_csv(csv_path)
        polars_csv_time = time.perf_counter() - t0
        results["polars_csv"] = {
            "time_sec": round(polars_csv_time, 4),
            "rows": len(df_csv),
            "rows_per_sec": round(len(df_csv) / polars_csv_time) if polars_csv_time > 0 else 0,
        }

        try:
            gc.collect()
            t0 = time.perf_counter()
            df_csv_pd = pd.read_csv(csv_path)
            pandas_csv_time = time.perf_counter() - t0
            results["pandas_csv"] = {
                "time_sec": round(pandas_csv_time, 4),
                "rows": len(df_csv_pd),
                "rows_per_sec": round(len(df_csv_pd) / pandas_csv_time) if pandas_csv_time > 0 else 0,
            }
        except Exception as e:
            results["pandas_csv"] = {"error": str(e)}

    return results


def benchmark_queries(store_path: Path) -> dict[str, Any]:
    """Benchmark common analytical queries via DuckDB."""
    import duckdb

    parquet_glob = str(store_path / "**" / "*.parquet")
    db = duckdb.connect(":memory:")

    try:
        db.execute(f"""
            CREATE VIEW prices AS
            SELECT * FROM read_parquet('{parquet_glob}', hive_partitioning=true)
        """)
    except Exception as e:
        return {"error": str(e)}

    queries = {
        "count_all": "SELECT COUNT(*) FROM prices",
        "latest_per_ticker": """
            SELECT ticker, date, close FROM prices
            QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) = 1
        """,
        "daily_returns_one_ticker": """
            SELECT date, close / LAG(close) OVER (ORDER BY date) - 1 as ret
            FROM prices WHERE ticker = (SELECT ticker FROM prices LIMIT 1)
            ORDER BY date
        """,
        "avg_volume_by_ticker": """
            SELECT ticker, AVG(volume) as avg_vol, COUNT(*) as days
            FROM prices GROUP BY ticker ORDER BY avg_vol DESC
        """,
        "correlation_matrix": """
            WITH returns AS (
                SELECT date, ticker, close / LAG(close) OVER (PARTITION BY ticker ORDER BY date) - 1 as ret
                FROM prices
            )
            SELECT a.ticker as t1, b.ticker as t2,
                   CORR(a.ret, b.ret) as correlation
            FROM returns a JOIN returns b ON a.date = b.date AND a.ticker < b.ticker
            GROUP BY a.ticker, b.ticker
            ORDER BY correlation DESC
            LIMIT 20
        """,
    }

    results: dict[str, Any] = {}
    for name, sql in queries.items():
        gc.collect()
        t0 = time.perf_counter()
        try:
            r = db.execute(sql).fetchdf()
            elapsed = time.perf_counter() - t0
            results[name] = {
                "time_ms": round(elapsed * 1000, 2),
                "result_rows": len(r),
            }
        except Exception as e:
            results[name] = {"error": str(e)}

    db.close()
    return results


def benchmark_storage(
    store_path: Path, csv_path: Path | None = None
) -> dict[str, Any]:
    """Compare storage sizes."""
    parquet_size = sum(f.stat().st_size for f in store_path.rglob("*.parquet"))
    results: dict[str, Any] = {
        "parquet_bytes": parquet_size,
        "parquet_mb": round(parquet_size / (1024 * 1024), 2),
    }

    if csv_path and csv_path.exists():
        csv_size = csv_path.stat().st_size
        results["csv_bytes"] = csv_size
        results["csv_mb"] = round(csv_size / (1024 * 1024), 2)
        if parquet_size > 0:
            results["compression_ratio"] = round(csv_size / parquet_size, 2)

    return results


def benchmark_memory(store_path: Path) -> dict[str, Any]:
    """Measure peak memory for loading the full dataset."""
    import tracemalloc
    import polars as pl

    parquet_glob = str(store_path / "**" / "*.parquet")

    tracemalloc.start()
    gc.collect()
    snapshot_before = tracemalloc.take_snapshot()
    mem_before = tracemalloc.get_traced_memory()

    df = pl.read_parquet(parquet_glob, hive_partitioning=True)
    rows = len(df)

    mem_after = tracemalloc.get_traced_memory()
    peak_mb = round(mem_after[1] / (1024 * 1024), 2)
    current_mb = round(mem_after[0] / (1024 * 1024), 2)
    tracemalloc.stop()

    return {
        "peak_memory_mb": peak_mb,
        "current_memory_mb": current_mb,
        "rows_loaded": rows,
        "bytes_per_row": round(mem_after[0] / rows) if rows > 0 else 0,
    }


def _get_hardware_info() -> dict[str, str]:
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cpu_count": str(os.cpu_count()),
    }


def print_benchmark_report(results: dict[str, Any]) -> None:
    """Print a formatted benchmark report."""
    print(f"\n{'='*70}")
    print("  MARKET DATA PIPELINE BENCHMARK")
    print(f"{'='*70}")
    print(f"\n  Hardware: {results.get('hardware', {}).get('platform', 'unknown')}")
    print(f"  CPUs: {results.get('hardware', {}).get('cpu_count', '?')}")

    read = results.get("read_benchmarks", {})
    if read:
        print(f"\n  {'Read Performance'}")
        print(f"  {'-'*50}")
        for name, stats in read.items():
            if "error" in stats:
                continue
            print(f"  {name:<25} {stats['time_sec']:>8.4f}s  {stats.get('rows_per_sec', 0):>12,} rows/sec")

    queries = results.get("query_benchmarks", {})
    if queries:
        print(f"\n  {'Query Latency (DuckDB)'}")
        print(f"  {'-'*50}")
        for name, stats in queries.items():
            if "error" in stats:
                continue
            print(f"  {name:<30} {stats['time_ms']:>8.2f}ms  ({stats['result_rows']} rows)")

    storage = results.get("storage", {})
    if storage:
        print(f"\n  {'Storage'}")
        print(f"  {'-'*50}")
        print(f"  Parquet: {storage.get('parquet_mb', 0):.2f} MB")
        if "csv_mb" in storage:
            print(f"  CSV:     {storage['csv_mb']:.2f} MB")
            print(f"  Compression ratio: {storage.get('compression_ratio', 0):.1f}x")

    mem = results.get("memory", {})
    if mem:
        print(f"\n  {'Memory'}")
        print(f"  {'-'*50}")
        print(f"  Peak: {mem.get('peak_memory_mb', 0):.1f} MB")
        print(f"  Rows: {mem.get('rows_loaded', 0):,}")
        print(f"  Bytes/row: {mem.get('bytes_per_row', 0)}")

    print(f"\n{'='*70}\n")
