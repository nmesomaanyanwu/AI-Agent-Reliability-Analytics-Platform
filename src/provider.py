"""LLM provider abstraction. Default: Anthropic (Claude). Swappable to OpenAI/Groq."""
from __future__ import annotations

import json
from typing import Any, Protocol

import structlog

from src.config import settings

logger = structlog.get_logger()


class LLMProvider(Protocol):
    def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str = "",
    ) -> dict:
        """Send messages + tool definitions, return response with potential tool_use blocks."""
        ...


class AnthropicProvider:
    def __init__(self, model: str | None = None, api_key: str | None = None):
        import anthropic
        self.model = model or settings.llm_model
        self.client = anthropic.Anthropic(api_key=api_key or settings.anthropic_api_key)

    def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str = "",
    ) -> dict:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 4096,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
        if system:
            kwargs["system"] = system

        response = self.client.messages.create(**kwargs)

        result: dict[str, Any] = {
            "role": "assistant",
            "content": [],
            "stop_reason": response.stop_reason,
            "usage": {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
        }
        for block in response.content:
            if block.type == "text":
                result["content"].append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                result["content"].append({
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                })
        return result


class OpenAIProvider:
    def __init__(self, model: str = "gpt-4o", api_key: str | None = None):
        from openai import OpenAI
        self.model = model
        self.client = OpenAI(api_key=api_key or settings.openai_api_key)

    def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str = "",
    ) -> dict:
        oai_messages = []
        if system:
            oai_messages.append({"role": "system", "content": system})

        for msg in messages:
            oai_messages.append(self._convert_message(msg))

        oai_tools = [self._convert_tool(t) for t in tools] if tools else None

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": oai_messages,
        }
        if oai_tools:
            kwargs["tools"] = oai_tools

        response = self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]

        content_blocks = []
        if choice.message.content:
            content_blocks.append({"type": "text", "text": choice.message.content})
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": json.loads(tc.function.arguments),
                })

        return {
            "role": "assistant",
            "content": content_blocks,
            "stop_reason": "tool_use" if choice.message.tool_calls else "end_turn",
            "usage": {
                "input_tokens": response.usage.prompt_tokens if response.usage else 0,
                "output_tokens": response.usage.completion_tokens if response.usage else 0,
            },
        }

    @staticmethod
    def _convert_message(msg: dict) -> dict:
        if msg["role"] == "tool_result":
            return {
                "role": "tool",
                "tool_call_id": msg.get("tool_use_id", ""),
                "content": json.dumps(msg.get("content", "")),
            }
        return {"role": msg["role"], "content": msg.get("text", str(msg.get("content", "")))}

    @staticmethod
    def _convert_tool(tool: dict) -> dict:
        return {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {}),
            },
        }


class GroqProvider(OpenAIProvider):
    def __init__(self, model: str = "llama-3.3-70b-versatile", api_key: str | None = None):
        from groq import Groq
        self.model = model
        self.client = Groq(api_key=api_key or settings.groq_api_key)


def get_provider(name: str | None = None) -> LLMProvider:
    name = name or settings.llm_provider
    if name == "anthropic":
        return AnthropicProvider(model=settings.llm_model)
    elif name == "openai":
        return OpenAIProvider(model=settings.llm_model)
    elif name == "groq":
        return GroqProvider(model=settings.llm_model)
    else:
        raise ValueError(f"Unknown provider: {name}")
