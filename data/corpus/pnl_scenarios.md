# P&L Scenario Analysis

## What-If Scenarios
Scenario analysis computes the portfolio profit or loss under hypothetical market moves.

Given a set of price shocks {ticker: percentage_change}:
1. For each position, compute the new price: new_price = current_price × (1 + shock).
2. P&L per position = quantity × (new_price - current_price).
3. Total portfolio P&L = sum of all position P&Ls.
4. P&L as percentage of portfolio value = total P&L / total portfolio value × 100.

## Common Scenario Types
- Single-stock stress: e.g., "AAPL drops 3%, rest unchanged."
- Sector stress: e.g., "All tech stocks drop 5%."
- Market-wide stress: e.g., "All stocks drop 2%."
- Custom multi-factor: different shocks per instrument.

## Limitations
- Assumes instantaneous price moves (no path dependency).
- Does not account for correlation changes under stress.
- Linear approximation: adequate for equities, not for options.
