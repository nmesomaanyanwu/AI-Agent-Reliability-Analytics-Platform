"""Multi-turn conversation state management.

Manages conversation history, context windows, and token budgets
for multi-turn interactions with the agent.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    role: str  # "user", "assistant", "system", "tool"
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None


@dataclass
class ConversationState:
    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    messages: list[Message] = field(default_factory=list)
    portfolio_context: str | None = None
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    turn_count: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0


class ConversationManager:
    """Manages multi-turn conversation state with token budget awareness."""

    def __init__(
        self,
        max_history: int = 20,
        max_tokens: int = 100_000,
        system_prompt: str = "",
    ):
        self._max_history = max_history
        self._max_tokens = max_tokens
        self._system_prompt = system_prompt
        self._sessions: dict[str, ConversationState] = {}

    def create_session(self, portfolio_id: str | None = None) -> ConversationState:
        state = ConversationState(portfolio_context=portfolio_id)
        self._sessions[state.session_id] = state
        return state

    def get_session(self, session_id: str) -> ConversationState | None:
        return self._sessions.get(session_id)

    def add_user_message(self, session_id: str, content: str) -> None:
        state = self._sessions.get(session_id)
        if state is None:
            raise ValueError(f"Session {session_id} not found")
        state.messages.append(Message(role="user", content=content))
        state.turn_count += 1

    def add_assistant_message(
        self,
        session_id: str,
        content: str,
        tool_calls: list[dict] | None = None,
        token_usage: dict[str, int] | None = None,
    ) -> None:
        state = self._sessions.get(session_id)
        if state is None:
            raise ValueError(f"Session {session_id} not found")
        state.messages.append(Message(
            role="assistant",
            content=content,
            tool_calls=tool_calls,
        ))
        if token_usage:
            state.total_input_tokens += token_usage.get("input_tokens", 0)
            state.total_output_tokens += token_usage.get("output_tokens", 0)

    def add_tool_result(
        self,
        session_id: str,
        tool_call_id: str,
        result: Any,
    ) -> None:
        state = self._sessions.get(session_id)
        if state is None:
            raise ValueError(f"Session {session_id} not found")
        state.messages.append(Message(
            role="tool",
            content=str(result),
            tool_call_id=tool_call_id,
        ))
        state.tool_results.append({"tool_call_id": tool_call_id, "result": result})

    def get_context_messages(self, session_id: str) -> list[dict[str, Any]]:
        """Get conversation messages formatted for the LLM, respecting token budget."""
        state = self._sessions.get(session_id)
        if state is None:
            return []

        messages = []
        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})

        history = state.messages[-self._max_history:]
        estimated_tokens = _estimate_tokens(self._system_prompt)

        for msg in history:
            msg_tokens = _estimate_tokens(msg.content)
            if estimated_tokens + msg_tokens > self._max_tokens:
                break
            estimated_tokens += msg_tokens

            entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.tool_calls:
                entry["tool_calls"] = msg.tool_calls
            if msg.tool_call_id:
                entry["tool_call_id"] = msg.tool_call_id
            messages.append(entry)

        return messages

    def get_session_summary(self, session_id: str) -> dict[str, Any]:
        state = self._sessions.get(session_id)
        if state is None:
            return {}
        return {
            "session_id": state.session_id,
            "turn_count": state.turn_count,
            "message_count": len(state.messages),
            "portfolio_context": state.portfolio_context,
            "total_input_tokens": state.total_input_tokens,
            "total_output_tokens": state.total_output_tokens,
            "tool_calls": len(state.tool_results),
        }

    def clear_session(self, session_id: str) -> None:
        if session_id in self._sessions:
            del self._sessions[session_id]

    @property
    def active_sessions(self) -> int:
        return len(self._sessions)


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English."""
    return len(text) // 4
