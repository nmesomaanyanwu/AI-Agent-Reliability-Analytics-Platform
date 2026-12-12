"""Ticker universes for market data ingestion.

Provides curated lists of tickers to achieve 10M+ observations with
real historical data. Using broad equity and ETF universes.
"""
from __future__ import annotations

SP500_SAMPLE = [
    "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "BRK-B", "LLY", "AVGO", "JPM",
    "XOM", "UNH", "V", "MA", "PG", "COST", "JNJ", "HD", "ABBV", "MRK",
    "WMT", "CRM", "BAC", "NFLX", "AMD", "CVX", "KO", "PEP", "TMO", "LIN",
    "ORCL", "ACN", "MCD", "ABT", "CSCO", "DHR", "ADBE", "WFC", "GE", "PM",
    "AXP", "MS", "IBM", "QCOM", "CAT", "GS", "ISRG", "NOW", "TXN", "INTU",
    "VZ", "BLK", "RTX", "AMGN", "NEE", "PFE", "T", "HON", "LOW", "UNP",
    "SPGI", "BKNG", "SYK", "ELV", "SCHW", "DE", "AMAT", "LMT", "PLD", "CB",
    "BSX", "MDLZ", "MMC", "ADI", "FI", "GILD", "LRCX", "ADP", "TJX", "VRTX",
    "CME", "SHW", "PANW", "MU", "SO", "CI", "KLAC", "PGR", "ZTS", "DUK",
    "SNPS", "CL", "ICE", "CDNS", "MCK", "ITW", "BDX", "CMG", "EOG", "MO",
]

ETFS = [
    "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "EFA", "EEM", "AGG", "BND",
    "TLT", "IEF", "SHY", "LQD", "HYG", "GLD", "SLV", "USO", "UNG", "VNQ",
    "XLF", "XLK", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE",
    "ARKK", "IBIT", "KWEB", "VWO", "IEMG", "VEA", "SCHD", "DVY", "VIG", "NOBL",
]

ADDITIONAL_EQUITIES = [
    "TSLA", "ARM", "PLTR", "COIN", "SQ", "SHOP", "SNOW", "CRWD", "DDOG", "ZS",
    "NET", "MDB", "TEAM", "TTD", "RBLX", "U", "SE", "GRAB", "BABA", "JD",
    "PDD", "NIO", "RIVN", "LCID", "F", "GM", "TM", "HMC", "STLA", "RACE",
    "BA", "LUV", "DAL", "UAL", "AAL", "CCL", "RCL", "NCLH", "MAR", "HLT",
    "DIS", "CMCSA", "WBD", "PARA", "SONY", "EA", "ATVI", "TTWO", "ROKU", "SPOT",
    "BX", "KKR", "APO", "ARES", "CG", "OWL", "HOOD", "IBKR", "MKTX", "NDAQ",
    "GPN", "FIS", "PYPL", "AFRM", "SOFI", "LC", "UPST", "NU", "XP", "STNE",
    "COP", "SLB", "HAL", "BKR", "OXY", "PXD", "FANG", "DVN", "MPC", "VLO",
    "NEM", "FCX", "BHP", "RIO", "VALE", "SCCO", "CLF", "AA", "X", "NUE",
    "LLY", "NVO", "AZN", "GSK", "SNY", "BMY", "MRNA", "REGN", "BIIB", "VRTX",
]

INTERNATIONAL_ETFS = [
    "FXI", "MCHI", "INDA", "EWJ", "EWG", "EWU", "EWZ", "GXC", "THD", "EPHE",
    "EWY", "EWT", "EWA", "EWC", "EWH", "EWS", "EWM", "EIDO", "TUR", "RSX",
]


def get_full_universe() -> list[str]:
    """Full universe: ~270 tickers. With 20+ years of daily data,
    this produces 10M+ observations."""
    all_tickers = set(SP500_SAMPLE + ETFS + ADDITIONAL_EQUITIES + INTERNATIONAL_ETFS)
    return sorted(all_tickers)


def get_core_universe() -> list[str]:
    """Core universe: ~100 S&P 500 names + 40 ETFs for faster ingestion."""
    return sorted(set(SP500_SAMPLE + ETFS))


def get_minimal_universe() -> list[str]:
    """Minimal universe: 10 tickers matching existing synthetic portfolios."""
    return ["AAPL", "CVX", "GOOGL", "GS", "JNJ", "JPM", "MSFT", "PFE", "PG", "XOM"]
