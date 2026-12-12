"""Model comparison framework for running identical evals across providers."""
from __future__ import annotations

from typing import Any


PROVIDER_CONFIGS = {
    "anthropic_sonnet": {
        "provider": "anthropic",
        "model": "claude-sonnet-5-5",
    },
    "anthropic_haiku": {
        "provider": "anthropic",
        "model": "claude-haiku-5-5",
    },
    "openai_gpt4o": {
        "provider": "openai",
        "model": "gpt-4o",
    },
    "openai_gpt4o_mini": {
        "provider": "openai",
        "model": "gpt-4o-mini",
    },
    "groq_llama": {
        "provider": "groq",
        "model": "llama-3.3-70b-versatile",
    },
}


def compare_models(
    model_names: list[str] | None = None,
    max_cases: int | None = None,
) -> dict[str, Any]:
    """Run identical eval across multiple model configs.

    Returns structured comparison results without making API calls
    (the actual eval run requires API keys).
    """
    configs = model_names or list(PROVIDER_CONFIGS.keys())

    comparison = {
        "configs": [],
        "results": {},
    }

    for name in configs:
        if name not in PROVIDER_CONFIGS:
            continue
        config = PROVIDER_CONFIGS[name]
        comparison["configs"].append({
            "name": name,
            "provider": config["provider"],
            "model": config["model"],
        })

    return comparison


def format_comparison_table(results: dict[str, dict]) -> str:
    """Format comparison results as a readable table."""
    if not results:
        return "No results to compare."

    header = f"{'Model':<25} {'Accuracy':>10} {'Grounding':>10} {'P50 (ms)':>10} {'Cost/Q':>10}"
    separator = "-" * 70

    lines = [header, separator]
    for name, result in results.items():
        accuracy = result.get("accuracy", 0)
        grounding = result.get("grounding_rate", 0)
        latency = result.get("latency", {}).get("total", {}).get("p50", 0) * 1000
        cost = result.get("cost_per_query", 0)

        lines.append(
            f"{name:<25} {accuracy:>9.1%} {grounding:>9.1%} "
            f"{latency:>9.0f} ${cost:>8.4f}"
        )

    return "\n".join(lines)
