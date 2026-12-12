"""CLI for market data ingestion and benchmarking.

Usage:
    python -m market_data ingest --universe full --start 2000-01-01
    python -m market_data ingest --universe core --start 2010-01-01
    python -m market_data ingest --universe minimal --start 2020-01-01
    python -m market_data benchmark
    python -m market_data stats
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

from market_data.benchmark import benchmark_all, print_benchmark_report
from market_data.pipeline import MarketDataPipeline
from market_data.provider import YFinanceProvider
from market_data.universe import get_core_universe, get_full_universe, get_minimal_universe


def main() -> None:
    parser = argparse.ArgumentParser(description="Market data pipeline CLI")
    sub = parser.add_subparsers(dest="command")

    ingest_p = sub.add_parser("ingest", help="Ingest market data")
    ingest_p.add_argument(
        "--universe",
        choices=["full", "core", "minimal"],
        default="core",
        help="Ticker universe size",
    )
    ingest_p.add_argument(
        "--start",
        default="2000-01-01",
        help="Start date (YYYY-MM-DD)",
    )
    ingest_p.add_argument(
        "--end",
        default=date.today().isoformat(),
        help="End date (YYYY-MM-DD)",
    )
    ingest_p.add_argument("--batch-size", type=int, default=50)
    ingest_p.add_argument(
        "--store",
        default=None,
        help="Path to Parquet store (default: data/market_store)",
    )

    bench_p = sub.add_parser("benchmark", help="Run benchmarks")
    bench_p.add_argument("--store", default=None)
    bench_p.add_argument("--csv", default=None, help="Path to CSV for comparison")

    stats_p = sub.add_parser("stats", help="Show store statistics")
    stats_p.add_argument("--store", default=None)

    fresh_p = sub.add_parser("freshness", help="Check data freshness")
    fresh_p.add_argument("--max-stale-days", type=int, default=3)
    fresh_p.add_argument("--store", default=None)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    store_path = Path(args.store) if args.store else None

    if args.command == "ingest":
        universes = {
            "full": get_full_universe,
            "core": get_core_universe,
            "minimal": get_minimal_universe,
        }
        tickers = universes[args.universe]()
        start = date.fromisoformat(args.start)
        end = date.fromisoformat(args.end)

        print(f"\nIngesting {len(tickers)} tickers from {start} to {end}")
        print(f"Universe: {args.universe}")

        provider = YFinanceProvider()
        pipeline = MarketDataPipeline(store_path) if store_path else MarketDataPipeline()
        result = pipeline.ingest(provider, tickers, start, end, batch_size=args.batch_size)

        print(f"\nIngestion complete:")
        print(f"  Rows: {result['total_rows']:,}")
        print(f"  Tickers: {result['total_tickers']}")
        print(f"  Time: {result['elapsed_sec']:.1f}s")
        print(f"  Rate: {result['rows_per_sec']:,} rows/sec")
        if result["quality_issues"]:
            print(f"  Quality issues: {len(result['quality_issues'])}")
            for issue in result["quality_issues"][:10]:
                print(f"    - {issue}")

    elif args.command == "benchmark":
        pipeline = MarketDataPipeline(store_path) if store_path else MarketDataPipeline()
        csv_path = Path(args.csv) if args.csv else None
        results = benchmark_all(pipeline.store_path, csv_path)
        print_benchmark_report(results)

    elif args.command == "stats":
        pipeline = MarketDataPipeline(store_path) if store_path else MarketDataPipeline()
        stats = pipeline.get_store_stats()
        print(f"\nMarket Data Store Statistics:")
        for k, v in stats.items():
            print(f"  {k}: {v}")

    elif args.command == "freshness":
        pipeline = MarketDataPipeline(store_path) if store_path else MarketDataPipeline()
        result = pipeline.check_freshness(args.max_stale_days)
        if result["all_fresh"]:
            print("\nAll tickers are fresh.")
        else:
            print(f"\nStale tickers ({len(result['stale_tickers'])}):")
            for t in result["stale_tickers"]:
                print(f"  {t['ticker']}: last date {t['last_date']}, {t['days_stale']} days stale")


if __name__ == "__main__":
    main()
