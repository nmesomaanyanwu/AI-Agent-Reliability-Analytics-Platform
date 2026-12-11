from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Instrument(BaseModel):
    ticker: str
    name: str
    sector: str
    quantity: int
    avg_cost: float


class Portfolio(BaseModel):
    portfolio_id: str
    holdings: list[Instrument]
    total_value: float = 0.0


class PriceRecord(BaseModel):
    date: str
    ticker: str
    price: float
    daily_return: float


class MarketSnapshot(BaseModel):
    tickers: list[str]
    latest_prices: dict[str, float]
    returns_matrix: dict[str, list[float]]  # ticker -> list of daily returns


class OrderBookLevel(BaseModel):
    price: float
    quantity: int


class OrderBook(BaseModel):
    ticker: str
    mid_price: float
    spread_bps: float
    bids: list[OrderBookLevel]
    asks: list[OrderBookLevel]
    avg_daily_volume: int


class VaRMethod(str, Enum):
    HISTORICAL = "historical"
    PARAMETRIC = "parametric"


class VaRResult(BaseModel):
    method: VaRMethod
    confidence: float
    portfolio_id: str
    var_pct: float = Field(description="VaR as a percentage of portfolio value")
    var_dollar: float = Field(description="VaR in dollar terms")
    portfolio_value: float
    lookback_days: int


class PnLScenario(BaseModel):
    shocks: dict[str, float] = Field(description="ticker -> percentage shock (e.g. -0.03 for -3%)")


class PositionPnL(BaseModel):
    ticker: str
    quantity: int
    current_price: float
    shocked_price: float
    pnl: float


class PnLResult(BaseModel):
    portfolio_id: str
    scenario: PnLScenario
    position_pnls: list[PositionPnL]
    total_pnl: float
    pnl_pct: float = Field(description="Total P&L as percentage of portfolio value")
    portfolio_value: float


class ImpactModel(str, Enum):
    LINEAR = "linear"
    SQRT = "sqrt"
    ORDERBOOK = "orderbook"


class ExecutionImpactResult(BaseModel):
    ticker: str
    side: str  # "buy" or "sell"
    quantity: int
    model: ImpactModel
    impact_bps: float = Field(description="Estimated price impact in basis points")
    estimated_cost: float = Field(description="Estimated dollar cost of impact")
    participation_rate: float = Field(description="Order size as fraction of ADV")
    mid_price: float


class RiskContribution(BaseModel):
    ticker: str
    weight: float
    marginal_contribution: float
    component_var: float
    pct_of_total: float = Field(description="Percentage of total portfolio VaR")


class RiskContributionResult(BaseModel):
    portfolio_id: str
    total_var: float
    confidence: float
    contributions: list[RiskContribution]
    diversification_ratio: float


class ToolCall(BaseModel):
    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


class Citation(BaseModel):
    tool_name: str
    field: str
    value: Any


class AgentAnswer(BaseModel):
    question: str
    answer_text: str
    numeric_fields: dict[str, float] = Field(
        default_factory=dict,
        description="Named numeric results (e.g. {'var_dollar': 12345.67})",
    )
    citations: list[Citation] = Field(default_factory=list)
    methodology_refs: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ValidationError(BaseModel):
    rule: str
    message: str
    field: str | None = None


class ValidatorVerdict(BaseModel):
    passed: bool
    errors: list[ValidationError] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checked_fields: int = 0
    grounded_fields: int = 0
