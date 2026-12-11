"""Demo: runs 3 example questions and prints structured answers with citations."""
from __future__ import annotations

import json
import sys

from src.agent import run_agent


DEMO_QUESTIONS = [
    {
        "question": "What is the 1-day 95% historical VaR of portfolio P001?",
        "portfolio_id": "P001",
    },
    {
        "question": "What's my P&L if JPM drops 3% and the rest is flat, for portfolio P001?",
        "portfolio_id": "P001",
    },
    {
        "question": "Can I sell 5,000 shares of AAPL without moving the price more than 10 bps?",
        "portfolio_id": "P001",
    },
]


def main():
    print("=" * 70)
    print("  ReliabilityAgent Demo")
    print("=" * 70)

    for i, q in enumerate(DEMO_QUESTIONS, 1):
        print(f"\n{'─'*70}")
        print(f"  Question {i}: {q['question']}")
        print(f"  Portfolio: {q['portfolio_id']}")
        print(f"{'─'*70}\n")

        try:
            result = run_agent(
                question=q["question"],
                portfolio_id=q["portfolio_id"],
            )

            if result.get("error"):
                print(f"  ERROR: {result['error']}")
                continue

            answer = result.get("answer")
            if answer:
                print(f"  Answer: {answer.get('answer_text', 'N/A')}\n")
                if answer.get("numeric_fields"):
                    print("  Numeric Results:")
                    for field, value in answer["numeric_fields"].items():
                        print(f"    {field}: {value}")
                if answer.get("citations"):
                    print("\n  Citations:")
                    for c in answer["citations"]:
                        print(f"    - {c['field']} = {c['value']} (from {c['tool_name']})")
                if answer.get("methodology_refs"):
                    print(f"\n  Methodology: {', '.join(answer['methodology_refs'])}")

            verdict = result.get("verdict")
            if verdict:
                status = "PASSED" if verdict["passed"] else "FAILED"
                print(f"\n  Validator: {status}")
                if verdict.get("errors"):
                    for e in verdict["errors"]:
                        print(f"    Error: {e['message']}")
                if verdict.get("warnings"):
                    for w in verdict["warnings"]:
                        print(f"    Warning: {w}")

            latencies = result.get("latencies", {})
            if latencies.get("total"):
                print(f"\n  Total latency: {latencies['total']*1000:.0f}ms")

        except Exception as e:
            print(f"  ERROR: {e}")

    print(f"\n{'='*70}")
    print("  Demo complete.")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
