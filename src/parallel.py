"""Parallel tool execution for concurrent independent tool calls."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import structlog

logger = structlog.get_logger()


def execute_tools_parallel(
    tool_calls: list[dict[str, Any]],
    executor_map: dict[str, Callable],
    max_workers: int = 4,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """Execute multiple tool calls in parallel.

    Args:
        tool_calls: List of {name, arguments} dicts from the LLM
        executor_map: Map of tool name → function
        max_workers: Thread pool size
        timeout: Max seconds per tool call

    Returns:
        List of {name, result, latency, error} dicts in original order
    """
    results = [None] * len(tool_calls)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_idx = {}
        for i, call in enumerate(tool_calls):
            name = call["name"]
            args = call.get("arguments", call.get("input", {}))

            fn = executor_map.get(name)
            if fn is None:
                results[i] = {
                    "name": name,
                    "result": None,
                    "error": f"Unknown tool: {name}",
                    "latency": 0,
                }
                continue

            future = pool.submit(_execute_one, fn, args)
            future_to_idx[future] = i

        for future in as_completed(future_to_idx, timeout=timeout):
            idx = future_to_idx[future]
            call = tool_calls[idx]
            try:
                result = future.result(timeout=timeout)
                results[idx] = result
            except Exception as e:
                results[idx] = {
                    "name": call["name"],
                    "result": None,
                    "error": str(e),
                    "latency": 0,
                }

    for i, r in enumerate(results):
        if r is None:
            results[i] = {
                "name": tool_calls[i]["name"],
                "result": None,
                "error": "timeout",
                "latency": timeout,
            }

    return results


def _execute_one(fn: Callable, args: dict) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        result = fn(**args)
        latency = time.perf_counter() - t0
        return {
            "name": fn.__name__ if hasattr(fn, "__name__") else "unknown",
            "result": result,
            "error": None,
            "latency": round(latency, 4),
        }
    except Exception as e:
        latency = time.perf_counter() - t0
        return {
            "name": fn.__name__ if hasattr(fn, "__name__") else "unknown",
            "result": None,
            "error": str(e),
            "latency": round(latency, 4),
        }
