from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def sample_portfolio_data():
    return {
        "portfolio_id": "P001",
        "holdings": [
            {"ticker": "JPM", "name": "JPMorgan Chase", "sector": "Financials", "quantity": 2094, "avg_cost": 180.0},
            {"ticker": "XOM", "name": "Exxon Mobil", "sector": "Energy", "quantity": 1032, "avg_cost": 95.0},
            {"ticker": "JNJ", "name": "Johnson & Johnson", "sector": "Healthcare", "quantity": 7203, "avg_cost": 160.0},
            {"ticker": "GS", "name": "Goldman Sachs", "sector": "Financials", "quantity": 7882, "avg_cost": 410.0},
        ],
    }


@pytest.fixture
def mock_provider():
    class MockProvider:
        def __init__(self, responses=None):
            self.responses = responses or []
            self.call_count = 0
            self.messages_history = []

        def chat_with_tools(self, messages, tools, system=""):
            self.messages_history.append(messages)
            if self.call_count < len(self.responses):
                resp = self.responses[self.call_count]
                self.call_count += 1
                return resp
            return {
                "role": "assistant",
                "content": [{"type": "text", "text": "{}"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 0, "output_tokens": 0},
            }

    return MockProvider
