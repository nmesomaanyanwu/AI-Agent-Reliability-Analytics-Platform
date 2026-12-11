"""Agent loop: LLM routes → tools compute → validator decides."""
from __future__ import annotations

import json
import time
from typing import Any

import structlog

from guard.injection import screen_input
from src.config import settings
from src.models import AgentAnswer, Citation, ToolCall, ValidatorVerdict
from src.provider import LLMProvider, get_provider
from telemetry.logger import Timer, log_run
from tools.registry import TOOL_DEFINITIONS, get_tool_executor
from validator.validator import validate_answer
from etl.events import EventEmitter

logger = structlog.get_logger()

SYSTEM_PROMPT_TEMPLATE = """You are a portfolio risk and execution assistant. You answer questions about
portfolio risk (VaR), P&L scenarios, execution impact, and risk contribution.

RULES:
1. NEVER produce numeric values from your own reasoning. ALL numbers must come from tool outputs.
2. For every question, call the appropriate tools to compute the answer.
3. After receiving tool results, format a structured answer citing which tool produced each number.
4. If a tool call fails, explain the error — do not guess or approximate.
5. Use methodology context provided to explain your reasoning, but never derive numbers from it.

When you have gathered all needed tool outputs, produce your final answer as a JSON object with:
- "answer_text": plain-English explanation
- "numeric_fields": dict of named numeric results (e.g. {{"var_dollar": 12345.67}})
- "citations": list of {{"tool_name": str, "field": str, "value": number}}
- "methodology_refs": list of methodology sources used

METHODOLOGY CONTEXT:
{rag_context}
"""


def run_agent(
    question: str,
    portfolio_id: str,
    provider: LLMProvider | None = None,
    enable_validator: bool = True,
    enable_rag: bool = True,
    enable_guard: bool = True,
    emitter: EventEmitter | None = None,
) -> dict[str, Any]:
    timer = Timer()
    executors = get_tool_executor()
    tool_outputs: list[dict[str, Any]] = []
    tool_calls_log: list[dict] = []
    emitter = emitter or EventEmitter()
    total_tokens = 0

    run_id = emitter.run_start(question, portfolio_id)

    timer.start("guard")
    if enable_guard:
        guard_result = screen_input(question)
        if guard_result["flagged"]:
            logger.warning("injection_blocked", flags=guard_result["flags"])
            timer.stop()
            emitter.run_complete(
                success=False, total_latency_ms=timer.total * 1000,
                total_tokens=0, retry_count=0, error="injection_blocked",
            )
            return {
                "error": "Input flagged as potential injection",
                "flags": guard_result["flags"],
                "answer": None,
                "run_id": run_id,
            }
        question = guard_result["cleaned_input"]
    timer.stop()

    provider = provider or get_provider()

    timer.start("rag")
    rag_context = ""
    if enable_rag:
        try:
            from rag.retriever import retrieve
            docs = retrieve(question, k=settings.rag_top_k)
            rag_context = "\n\n".join(d["text"] for d in docs)
        except Exception as e:
            logger.warning("rag_failed", error=str(e))
    timer.stop()

    system = SYSTEM_PROMPT_TEMPLATE.format(rag_context=rag_context or "No methodology context available.")

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": f"Portfolio: {portfolio_id}\nQuestion: {question}"}
    ]

    answer: AgentAnswer | None = None
    verdict: ValidatorVerdict | None = None

    for attempt in range(settings.max_agent_retries):
        emitter.model_call_start(attempt)
        timer.start(f"llm_call_{attempt}")
        t_llm = time.perf_counter()
        response = provider.chat_with_tools(messages, TOOL_DEFINITIONS, system=system)
        llm_latency = (time.perf_counter() - t_llm) * 1000
        timer.stop()

        usage = response.get("usage", {})
        tokens_in = usage.get("input_tokens", 0)
        tokens_out = usage.get("output_tokens", 0)
        total_tokens += tokens_in + tokens_out
        emitter.model_call_end(
            attempt=attempt,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=llm_latency,
            stop_reason=response.get("stop_reason", "unknown"),
        )

        text_parts = []
        tool_use_blocks = []
        for block in response["content"]:
            if block["type"] == "text":
                text_parts.append(block["text"])
            elif block["type"] == "tool_use":
                tool_use_blocks.append(block)

        if tool_use_blocks:
            messages.append({"role": "assistant", "content": response["content"]})

            for tool_block in tool_use_blocks:
                tool_name = tool_block["name"]
                tool_input = tool_block["input"]

                emitter.tool_call_start(tool_name, tool_input)
                timer.start(f"tool_{tool_name}_{attempt}")
                t_tool = time.perf_counter()
                try:
                    executor = executors.get(tool_name)
                    if not executor:
                        raise ValueError(f"Unknown tool: {tool_name}")
                    result = executor(**tool_input)
                    tool_latency = (time.perf_counter() - t_tool) * 1000
                    tool_outputs.append(result)
                    tool_calls_log.append({
                        "tool_name": tool_name,
                        "arguments": tool_input,
                        "result": result,
                    })
                    emitter.tool_call_end(
                        tool_name, latency_ms=tool_latency,
                        success=True, output_size=len(json.dumps(result)),
                    )
                except Exception as e:
                    tool_latency = (time.perf_counter() - t_tool) * 1000
                    result = {"error": str(e)}
                    tool_calls_log.append({
                        "tool_name": tool_name,
                        "arguments": tool_input,
                        "result": result,
                    })
                    emitter.tool_call_end(
                        tool_name, latency_ms=tool_latency,
                        success=False, output_size=0,
                    )
                timer.stop()

                messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": tool_block["id"],
                        "content": json.dumps(result),
                    }],
                })

            continue

        full_text = "\n".join(text_parts)
        answer = _parse_answer(full_text, question, tool_calls_log)

        if enable_validator:
            emitter.validation_start(attempt)
            timer.start(f"validator_{attempt}")
            verdict = validate_answer(answer, tool_outputs, settings.validator_tolerance)
            timer.stop()
            emitter.validation_end(
                attempt=attempt,
                passed=verdict.passed,
                errors=[e.message for e in verdict.errors],
            )

            if not verdict.passed:
                logger.info(
                    "validator_rejected",
                    attempt=attempt,
                    errors=[e.message for e in verdict.errors],
                )
                error_msg = "Validator rejected your answer:\n" + "\n".join(
                    f"- {e.message}" for e in verdict.errors
                )
                messages.append({"role": "assistant", "content": response["content"]})
                messages.append({"role": "user", "content": error_msg})
                answer = None
                continue

        break

    latencies = timer.stages
    latencies["total"] = timer.total

    emitter.run_complete(
        success=answer is not None,
        total_latency_ms=timer.total * 1000,
        total_tokens=total_tokens,
        retry_count=max(0, attempt) if 'attempt' in dir() else 0,
    )

    result_dict: dict[str, Any] = {
        "answer": answer.model_dump() if answer else None,
        "verdict": verdict.model_dump() if verdict else None,
        "tool_calls": tool_calls_log,
        "latencies": latencies,
        "run_id": run_id,
    }

    log_run(
        question=question,
        portfolio_id=portfolio_id,
        tool_calls=tool_calls_log,
        validator_verdict=verdict.model_dump() if verdict else {"passed": True},
        answer=answer.model_dump() if answer else None,
        latencies=latencies,
    )

    return result_dict


def _parse_answer(text: str, question: str, tool_calls: list[dict]) -> AgentAnswer:
    try:
        json_start = text.find("{")
        json_end = text.rfind("}") + 1
        if json_start >= 0 and json_end > json_start:
            parsed = json.loads(text[json_start:json_end])
            citations = [
                Citation(**c) for c in parsed.get("citations", [])
            ]
            return AgentAnswer(
                question=question,
                answer_text=parsed.get("answer_text", text),
                numeric_fields=parsed.get("numeric_fields", {}),
                citations=citations,
                methodology_refs=parsed.get("methodology_refs", []),
                tool_calls=[ToolCall(**tc) for tc in tool_calls],
            )
    except (json.JSONDecodeError, KeyError, TypeError):
        pass

    return AgentAnswer(
        question=question,
        answer_text=text,
        numeric_fields={},
        citations=[],
        methodology_refs=[],
        tool_calls=[ToolCall(**tc) for tc in tool_calls],
    )
