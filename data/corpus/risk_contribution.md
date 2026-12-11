# Risk Contribution Methodology

## Marginal Risk Contribution
Each position's contribution to total portfolio risk. For a portfolio with covariance matrix Σ and weight vector w:

Portfolio variance = w' Σ w
Marginal contribution of asset i = (Σ w)_i / √(w' Σ w)

## Component Risk
The portion of total portfolio risk attributable to each position:

Component VaR_i = w_i × marginal_contribution_i × total_VaR

The sum of all component VaRs equals the total portfolio VaR (Euler decomposition).

## Interpretation
- A position with high component risk contributes disproportionately to portfolio losses.
- Useful for identifying concentration risk and hedging priorities.
- Correlated positions amplify each other's risk contribution.

## Diversification Benefit
The difference between the sum of individual VaRs and portfolio VaR.
Diversification ratio = portfolio VaR / sum of individual VaRs (always ≤ 1).
