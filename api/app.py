"""FastAPI endpoint: POST a question + portfolio_id → structured answer."""
from __future__ import annotations

from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException

from src.agent import run_agent

app = FastAPI(
    title="ReliabilityAgent API",
    description="Portfolio risk & execution assistant with independent validation",
    version="0.1.0",
)


class AskRequest(BaseModel):
    question: str = Field(description="Natural language question about the portfolio")
    portfolio_id: str = Field(description="Portfolio identifier (e.g. 'P001')")
    enable_validator: bool = True
    enable_rag: bool = True


class AskResponse(BaseModel):
    answer: dict | None
    verdict: dict | None
    tool_calls: list[dict]
    latencies: dict


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    try:
        result = run_agent(
            question=request.question,
            portfolio_id=request.portfolio_id,
            enable_validator=request.enable_validator,
            enable_rag=request.enable_rag,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if "error" in result and result.get("answer") is None:
        raise HTTPException(status_code=400, detail=result["error"])

    return AskResponse(
        answer=result.get("answer"),
        verdict=result.get("verdict"),
        tool_calls=result.get("tool_calls", []),
        latencies=result.get("latencies", {}),
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/portfolios")
def list_portfolios():
    import pandas as pd
    from src.config import settings
    df = pd.read_csv(settings.data_dir / "portfolios.csv")
    return {"portfolios": sorted(df["portfolio_id"].unique().tolist())}
