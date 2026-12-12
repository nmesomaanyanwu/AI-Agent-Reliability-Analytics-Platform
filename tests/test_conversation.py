"""Tests for multi-turn conversation management."""
from __future__ import annotations

import pytest

from src.conversation import ConversationManager


class TestConversationManager:
    def test_create_session(self):
        mgr = ConversationManager()
        state = mgr.create_session("P001")
        assert state.session_id
        assert state.portfolio_context == "P001"

    def test_add_messages(self):
        mgr = ConversationManager()
        state = mgr.create_session()
        mgr.add_user_message(state.session_id, "What is the VaR?")
        mgr.add_assistant_message(state.session_id, "The VaR is 1.6%.")
        assert len(state.messages) == 2
        assert state.turn_count == 1

    def test_get_context_messages(self):
        mgr = ConversationManager(system_prompt="You are a risk analyst.")
        state = mgr.create_session()
        mgr.add_user_message(state.session_id, "Hello")
        messages = mgr.get_context_messages(state.session_id)
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_history_truncation(self):
        mgr = ConversationManager(max_history=4)
        state = mgr.create_session()
        for i in range(10):
            mgr.add_user_message(state.session_id, f"Message {i}")
        messages = mgr.get_context_messages(state.session_id)
        user_msgs = [m for m in messages if m["role"] == "user"]
        assert len(user_msgs) <= 4

    def test_token_budget(self):
        mgr = ConversationManager(max_tokens=50)
        state = mgr.create_session()
        mgr.add_user_message(state.session_id, "a" * 100)
        mgr.add_user_message(state.session_id, "b" * 100)
        mgr.add_user_message(state.session_id, "short msg")
        messages = mgr.get_context_messages(state.session_id)
        assert len(messages) < 3  # budget limits messages included

    def test_tool_results(self):
        mgr = ConversationManager()
        state = mgr.create_session()
        mgr.add_user_message(state.session_id, "Calculate VaR")
        mgr.add_tool_result(state.session_id, "call_1", {"var": 0.016})
        assert len(state.tool_results) == 1

    def test_session_summary(self):
        mgr = ConversationManager()
        state = mgr.create_session("P002")
        mgr.add_user_message(state.session_id, "Hello")
        mgr.add_assistant_message(
            state.session_id, "Hi",
            token_usage={"input_tokens": 100, "output_tokens": 50},
        )
        summary = mgr.get_session_summary(state.session_id)
        assert summary["turn_count"] == 1
        assert summary["total_input_tokens"] == 100

    def test_clear_session(self):
        mgr = ConversationManager()
        state = mgr.create_session()
        sid = state.session_id
        mgr.clear_session(sid)
        assert mgr.get_session(sid) is None

    def test_multiple_sessions(self):
        mgr = ConversationManager()
        s1 = mgr.create_session("P001")
        s2 = mgr.create_session("P002")
        assert mgr.active_sessions == 2
        assert s1.session_id != s2.session_id

    def test_nonexistent_session(self):
        mgr = ConversationManager()
        with pytest.raises(ValueError):
            mgr.add_user_message("fake", "hi")
