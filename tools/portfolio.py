from __future__ import annotations

import pandas as pd

from src.config import settings
from src.models import Instrument, Portfolio


def load_portfolio(portfolio_id: str) -> Portfolio:
    df = pd.read_csv(settings.data_dir / "portfolios.csv")
    df_p = df[df["portfolio_id"] == portfolio_id]
    if df_p.empty:
        raise ValueError(f"Portfolio {portfolio_id} not found")

    snapshot = pd.read_csv(settings.data_dir / "market_snapshot.csv")
    latest = snapshot.sort_values("date").groupby("ticker").last()["price"].to_dict()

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
        price = latest.get(inst.ticker, inst.avg_cost)
        total_value += inst.quantity * price

    return Portfolio(
        portfolio_id=portfolio_id,
        holdings=holdings,
        total_value=round(total_value, 2),
    )
