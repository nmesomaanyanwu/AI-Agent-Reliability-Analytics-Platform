# Instrument Specifications

## Equities
All instruments in this system are US-listed common stocks. Key properties:
- Quoted in USD.
- Standard lot size: 1 share (no minimum).
- Settlement: T+1 (trade date + 1 business day).
- Trading hours: 9:30 AM - 4:00 PM Eastern.

## Sectors Covered
- Technology: AAPL, MSFT, GOOGL
- Financials: JPM, GS
- Healthcare: JNJ, PFE
- Energy: XOM, CVX
- Consumer Staples: PG

## Price and Return Conventions
- Prices: mid-price (average of best bid and best ask).
- Returns: simple daily returns = (P_t - P_{t-1}) / P_{t-1}.
- For VaR calculations, log returns may be used: ln(P_t / P_{t-1}).

## Position Sizing
- Quantity: number of shares held (positive = long, negative = short).
- Market value = quantity × current price.
- Portfolio weight = position market value / total portfolio market value.
