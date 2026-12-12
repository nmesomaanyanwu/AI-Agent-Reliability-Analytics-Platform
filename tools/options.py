"""Black-Scholes options pricing and Greeks.

Implements: pricing (call/put), delta, gamma, vega, theta, rho,
implied volatility (Newton-Raphson), and stress scenario analysis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import norm


@dataclass
class OptionGreeks:
    option_type: str  # "call" or "put"
    spot: float
    strike: float
    time_to_expiry: float
    risk_free_rate: float
    volatility: float
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    d1: float
    d2: float


@dataclass
class ImpliedVolResult:
    implied_vol: float
    market_price: float
    model_price: float
    iterations: int
    converged: bool


@dataclass
class ScenarioResult:
    base_price: float
    base_greeks: OptionGreeks
    scenarios: list[dict[str, Any]]


def black_scholes_price(
    spot: float,
    strike: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
) -> float:
    """Black-Scholes option price."""
    if T <= 0:
        if option_type == "call":
            return max(spot - strike, 0)
        return max(strike - spot, 0)

    d1 = (np.log(spot / strike) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return float(spot * norm.cdf(d1) - strike * np.exp(-r * T) * norm.cdf(d2))
    else:
        return float(strike * np.exp(-r * T) * norm.cdf(-d2) - spot * norm.cdf(-d1))


def compute_greeks(
    spot: float,
    strike: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
) -> OptionGreeks:
    """Compute all Greeks for an option."""
    if T <= 0:
        price = max(spot - strike, 0) if option_type == "call" else max(strike - spot, 0)
        itm = (spot > strike) if option_type == "call" else (spot < strike)
        return OptionGreeks(
            option_type=option_type, spot=spot, strike=strike,
            time_to_expiry=T, risk_free_rate=r, volatility=sigma,
            price=price, delta=1.0 if itm else 0.0,
            gamma=0, vega=0, theta=0, rho=0, d1=0, d2=0,
        )

    d1 = (np.log(spot / strike) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    sqrt_T = np.sqrt(T)

    price = black_scholes_price(spot, strike, T, r, sigma, option_type)

    if option_type == "call":
        delta = float(norm.cdf(d1))
        theta = float(
            -(spot * norm.pdf(d1) * sigma) / (2 * sqrt_T)
            - r * strike * np.exp(-r * T) * norm.cdf(d2)
        ) / 365.0
        rho = float(strike * T * np.exp(-r * T) * norm.cdf(d2)) / 100.0
    else:
        delta = float(norm.cdf(d1) - 1)
        theta = float(
            -(spot * norm.pdf(d1) * sigma) / (2 * sqrt_T)
            + r * strike * np.exp(-r * T) * norm.cdf(-d2)
        ) / 365.0
        rho = float(-strike * T * np.exp(-r * T) * norm.cdf(-d2)) / 100.0

    gamma = float(norm.pdf(d1) / (spot * sigma * sqrt_T))
    vega = float(spot * norm.pdf(d1) * sqrt_T) / 100.0

    return OptionGreeks(
        option_type=option_type,
        spot=round(spot, 4),
        strike=round(strike, 4),
        time_to_expiry=round(T, 6),
        risk_free_rate=round(r, 6),
        volatility=round(sigma, 6),
        price=round(price, 4),
        delta=round(delta, 6),
        gamma=round(gamma, 6),
        vega=round(vega, 6),
        theta=round(theta, 6),
        rho=round(rho, 6),
        d1=round(float(d1), 6),
        d2=round(float(d2), 6),
    )


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    T: float,
    r: float,
    option_type: str = "call",
    tol: float = 1e-6,
    max_iter: int = 100,
) -> ImpliedVolResult:
    """Compute implied volatility using Newton-Raphson."""
    sigma = 0.3  # initial guess

    for i in range(max_iter):
        price = black_scholes_price(spot, strike, T, r, sigma, option_type)
        diff = price - market_price

        if abs(diff) < tol:
            return ImpliedVolResult(
                implied_vol=round(sigma, 6),
                market_price=market_price,
                model_price=round(price, 4),
                iterations=i + 1,
                converged=True,
            )

        d1 = (np.log(spot / strike) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        vega = spot * norm.pdf(d1) * np.sqrt(T)

        if vega < 1e-10:
            break

        sigma -= diff / vega
        sigma = max(0.001, min(sigma, 5.0))

    return ImpliedVolResult(
        implied_vol=round(sigma, 6),
        market_price=market_price,
        model_price=round(black_scholes_price(spot, strike, T, r, sigma, option_type), 4),
        iterations=max_iter,
        converged=False,
    )


def run_scenario_analysis(
    spot: float,
    strike: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    spot_shocks: list[float] | None = None,
    vol_shocks: list[float] | None = None,
    time_steps: list[float] | None = None,
) -> ScenarioResult:
    """Run stress scenarios varying spot, vol, and time."""
    base = compute_greeks(spot, strike, T, r, sigma, option_type)
    scenarios = []

    for shock in (spot_shocks or [-0.20, -0.10, -0.05, 0.05, 0.10, 0.20]):
        new_spot = spot * (1 + shock)
        greeks = compute_greeks(new_spot, strike, T, r, sigma, option_type)
        scenarios.append({
            "type": "spot_shock",
            "shock": shock,
            "new_spot": round(new_spot, 2),
            "new_price": greeks.price,
            "price_change": round(greeks.price - base.price, 4),
            "new_delta": greeks.delta,
        })

    for vol_shock in (vol_shocks or [-0.10, -0.05, 0.05, 0.10]):
        new_sigma = sigma * (1 + vol_shock)
        greeks = compute_greeks(spot, strike, T, r, new_sigma, option_type)
        scenarios.append({
            "type": "vol_shock",
            "shock": vol_shock,
            "new_vol": round(new_sigma, 4),
            "new_price": greeks.price,
            "price_change": round(greeks.price - base.price, 4),
        })

    for dt in (time_steps or [1/365, 7/365, 30/365, 90/365]):
        new_T = max(T - dt, 0)
        greeks = compute_greeks(spot, strike, new_T, r, sigma, option_type)
        scenarios.append({
            "type": "time_decay",
            "days_forward": round(dt * 365),
            "new_T": round(new_T, 4),
            "new_price": greeks.price,
            "price_change": round(greeks.price - base.price, 4),
        })

    return ScenarioResult(
        base_price=base.price,
        base_greeks=base,
        scenarios=scenarios,
    )
