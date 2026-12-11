# Market Impact Models

## Linear Impact Model
Estimates price impact as proportional to trade size relative to available liquidity.

Impact (bps) = λ × (quantity / ADV)

Where:
- λ is the impact coefficient (typically 1-10 bps per 1% of ADV)
- quantity is the number of shares to trade
- ADV is average daily volume

## Square-Root Impact Model
Based on empirical research (Almgren et al.), impact scales with the square root of participation rate.

Impact (bps) = σ_daily × γ × √(quantity / ADV)

Where:
- σ_daily is the daily volatility in bps
- γ is the impact coefficient (typically 0.1 to 0.5)
- The square root captures the diminishing marginal impact of larger orders

## Order Book Impact
Direct estimation from the visible order book:
1. Walk through the order book levels (bids for sells, asks for buys).
2. Accumulate quantity at each level until the order is filled.
3. Compute the volume-weighted average execution price.
4. Impact = (VWAP - mid_price) / mid_price × 10000 (in bps).

## Practical Considerations
- Orders exceeding 1% of ADV typically have significant impact.
- Impact is higher for less liquid instruments.
- The visible order book underestimates true liquidity (hidden orders, reserve orders).
