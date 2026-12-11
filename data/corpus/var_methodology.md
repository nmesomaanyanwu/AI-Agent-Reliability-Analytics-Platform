# Value at Risk (VaR) Methodology

## Historical VaR
Historical VaR estimates the maximum expected loss over a given time horizon at a specified confidence level, using actual historical returns. The method:
1. Collect daily portfolio returns over the lookback window (typically 252 trading days).
2. Sort returns from worst to best.
3. The VaR at confidence level α is the (1-α) quantile of the return distribution.
4. Dollar VaR = portfolio value × VaR percentage.

Advantages: No distributional assumptions. Captures fat tails if present in the data.
Limitations: Assumes the future resembles the past. Sensitive to the lookback window length.

## Parametric (Variance-Covariance) VaR
Assumes returns are normally distributed. The method:
1. Estimate the portfolio's mean return (μ) and standard deviation (σ) from historical data.
2. VaR at confidence α = μ - z_α × σ, where z_α is the standard normal quantile.
3. For a portfolio, σ is computed from the covariance matrix of individual asset returns weighted by portfolio weights.

Advantages: Computationally simple. Easy to decompose by risk factor.
Limitations: Underestimates tail risk if returns are non-normal.

## Confidence Levels
Standard choices: 95% (regulatory common), 99% (Basel requirement for market risk).
Higher confidence → larger VaR number → more conservative estimate.
