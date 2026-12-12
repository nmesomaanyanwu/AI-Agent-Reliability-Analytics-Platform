from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_prefix": "RA_", "env_file": ".env", "extra": "ignore"}

    anthropic_api_key: str = ""
    openai_api_key: str = ""
    groq_api_key: str = ""

    llm_provider: str = "anthropic"
    llm_model: str = "claude-sonnet-5-5"

    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "reliability_agent"

    postgres_dsn: str = "postgresql://postgres:postgres@localhost:5432/agent_telemetry"

    data_dir: Path = Path(__file__).resolve().parent.parent / "data"
    corpus_dir: Path = Path(__file__).resolve().parent.parent / "data" / "corpus"

    var_confidence: float = 0.95
    var_lookback_days: int = 252
    max_agent_retries: int = 3
    validator_tolerance: float = 0.05

    embedding_model: str = "all-MiniLM-L6-v2"
    rag_top_k: int = 3

    market_data_source: str = "auto"  # "auto" (Parquet if available, else CSV), "csv", "real"


settings = Settings()
