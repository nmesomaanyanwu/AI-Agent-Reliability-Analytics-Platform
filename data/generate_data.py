"""Generate synthetic but realistic market data with fixed seed for reproducibility."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DATA_DIR = Path(__file__).resolve().parent

INSTRUMENTS = [
    {"ticker": "AAPL", "name": "Apple Inc.", "sector": "Technology"},
    {"ticker": "MSFT", "name": "Microsoft Corp.", "sector": "Technology"},
    {"ticker": "GOOGL", "name": "Alphabet Inc.", "sector": "Technology"},
    {"ticker": "JPM", "name": "JPMorgan Chase", "sector": "Financials"},
    {"ticker": "GS", "name": "Goldman Sachs", "sector": "Financials"},
    {"ticker": "JNJ", "name": "Johnson & Johnson", "sector": "Healthcare"},
    {"ticker": "PFE", "name": "Pfizer Inc.", "sector": "Healthcare"},
    {"ticker": "XOM", "name": "Exxon Mobil", "sector": "Energy"},
    {"ticker": "CVX", "name": "Chevron Corp.", "sector": "Energy"},
    {"ticker": "PG", "name": "Procter & Gamble", "sector": "Consumer Staples"},
]


def generate_portfolios() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    base_prices = {
        "AAPL": 185.0, "MSFT": 370.0, "GOOGL": 140.0, "JPM": 195.0, "GS": 400.0,
        "JNJ": 155.0, "PFE": 28.0, "XOM": 105.0, "CVX": 155.0, "PG": 160.0,
    }
    for pid in range(1, 4):
        n_holdings = rng.integers(4, 8)
        chosen = rng.choice(len(INSTRUMENTS), size=n_holdings, replace=False)
        for idx in chosen:
            inst = INSTRUMENTS[idx]
            qty = int(rng.integers(100, 10001))
            rows.append({
                "portfolio_id": f"P{pid:03d}",
                "ticker": inst["ticker"],
                "name": inst["name"],
                "sector": inst["sector"],
                "quantity": qty,
                "avg_cost": round(base_prices[inst["ticker"]] * rng.uniform(0.85, 1.15), 2),
            })
    return pd.DataFrame(rows)


def generate_market_snapshot(n_days: int = 252) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 1)
    dates = pd.bdate_range(end="2024-09-30", periods=n_days)
    base_prices = {
        "AAPL": 150.0, "MSFT": 310.0, "GOOGL": 120.0, "JPM": 160.0, "GS": 340.0,
        "JNJ": 150.0, "PFE": 30.0, "XOM": 90.0, "CVX": 140.0, "PG": 150.0,
    }
    annual_vols = {
        "AAPL": 0.28, "MSFT": 0.25, "GOOGL": 0.30, "JPM": 0.22, "GS": 0.26,
        "JNJ": 0.15, "PFE": 0.35, "XOM": 0.20, "CVX": 0.22, "PG": 0.14,
    }
    records = []
    for ticker in base_prices:
        daily_vol = annual_vols[ticker] / np.sqrt(252)
        returns = rng.normal(0.0003, daily_vol, size=n_days)
        prices = [base_prices[ticker]]
        for r in returns[1:]:
            prices.append(prices[-1] * (1 + r))
        for i, date in enumerate(dates):
            records.append({
                "date": date.strftime("%Y-%m-%d"),
                "ticker": ticker,
                "price": round(prices[i], 2),
                "daily_return": round(returns[i], 6),
            })
    return pd.DataFrame(records)


def generate_orderbooks() -> dict[str, dict]:
    rng = np.random.default_rng(SEED + 2)
    books = {}
    base_prices = {
        "AAPL": 185.0, "MSFT": 370.0, "GOOGL": 140.0, "JPM": 195.0, "GS": 400.0,
        "JNJ": 155.0, "PFE": 28.0, "XOM": 105.0, "CVX": 155.0, "PG": 160.0,
    }
    for ticker, mid in base_prices.items():
        spread_bps = rng.uniform(1, 5)
        spread = mid * spread_bps / 10000
        bid_base = mid - spread / 2
        ask_base = mid + spread / 2
        bids, asks = [], []
        for level in range(10):
            bp = round(bid_base - level * spread * 0.5, 2)
            ap = round(ask_base + level * spread * 0.5, 2)
            bq = int(rng.integers(500, 5001))
            aq = int(rng.integers(500, 5001))
            bids.append({"price": bp, "quantity": bq})
            asks.append({"price": ap, "quantity": aq})
        adv = int(rng.integers(2_000_000, 20_000_001))
        books[ticker] = {
            "ticker": ticker,
            "mid_price": round(mid, 2),
            "spread_bps": round(spread_bps, 2),
            "bids": bids,
            "asks": asks,
            "avg_daily_volume": adv,
        }
    return books


def main() -> None:
    portfolios = generate_portfolios()
    portfolios.to_csv(DATA_DIR / "portfolios.csv", index=False)
    print(f"Generated portfolios.csv: {len(portfolios)} rows")

    snapshot = generate_market_snapshot()
    snapshot.to_csv(DATA_DIR / "market_snapshot.csv", index=False)
    print(f"Generated market_snapshot.csv: {len(snapshot)} rows")

    orderbooks = generate_orderbooks()
    ob_dir = DATA_DIR / "orderbook"
    ob_dir.mkdir(exist_ok=True)
    for ticker, book in orderbooks.items():
        with open(ob_dir / f"{ticker}.json", "w") as f:
            json.dump(book, f, indent=2)
    print(f"Generated {len(orderbooks)} orderbook files")


if __name__ == "__main__":
    main()
