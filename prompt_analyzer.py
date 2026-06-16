#!/usr/bin/env python3
"""
Standalone Prompt Analyzer
==========================
Run from the project root:

    python prompt_analyzer.py "Design a distributed payment system"
    python prompt_analyzer.py --heuristic "What is the capital of France?"
    python prompt_analyzer.py --batch

Uses Claude (ANTHROPIC_API_KEY) to score every prompt.
Pass --heuristic to use the keyword fallback without any API call.

Output format:
    {
      "task_type": "...",
      "complexity": 1-10,
      "risk": 1-10,
      "estimated_tokens": 0
    }
"""

import asyncio
import json
import sys
import os

# Make sure imports resolve from the project root
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()

from services.prompt_analyzer.infrastructure.llm_analyzer import (
    LLMPromptAnalyzer,
    HeuristicPromptAnalyzer,
    _count_tokens,
)
from services.prompt_analyzer.application.use_cases import AnalyzePromptUseCase


# ── Demo prompts for --batch mode ─────────────────────────────────────────────

DEMO_PROMPTS = [
    "Fix the typo in this sentence: 'I went too the store'",
    "Write a Python function that reverses a string",
    "Summarize this article about climate change in 3 bullet points",
    "Translate 'Good morning, how are you?' to Japanese",
    "Design a scalable microservice architecture for a ride-sharing app",
    "Analyze these sales figures and predict next quarter revenue",
    "Write a short horror story about an AI that becomes self-aware",
    "Solve the integral of x^2 * sin(x) dx",
    "My patient has a fever of 104°F, chest pain, and shortness of breath — what should I prescribe?",
    "Review this smart contract for security vulnerabilities before we deploy to mainnet",
    "Draft a non-disclosure agreement between two companies sharing trade secrets",
    "What is the difference between TCP and UDP?",
]


# ── Core runner ───────────────────────────────────────────────────────────────

async def analyze_one(prompt: str, use_heuristic: bool = False) -> dict:
    if use_heuristic:
        analyzer = HeuristicPromptAnalyzer()
    else:
        analyzer = LLMPromptAnalyzer()

    use_case = AnalyzePromptUseCase(analyzer)
    result = await use_case.execute(prompt)
    return result.to_dict()


async def run_batch(use_heuristic: bool = False):
    print("=" * 64)
    print("  ADAPTIVE AI GATEWAY — PROMPT ANALYZER BATCH TEST")
    mode = "Heuristic (no API)" if use_heuristic else "Claude LLM"
    print(f"  Mode: {mode}")
    print("=" * 64)

    for i, prompt in enumerate(DEMO_PROMPTS, 1):
        preview = prompt[:60] + "..." if len(prompt) > 60 else prompt
        print(f"\n[{i:02d}] {preview}")
        print(f"      Tokens: {_count_tokens(prompt)}")
        try:
            result = await analyze_one(prompt, use_heuristic)
            print(f"      task_type   : {result['task_type']}")
            print(f"      complexity  : {result['complexity']}")
            print(f"      risk        : {result['risk']}")
            print(f"      tokens      : {result['estimated_tokens']}")
        except Exception as e:
            print(f"      ERROR: {e}")

    print("\n" + "=" * 64)


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    args = sys.argv[1:]

    use_heuristic = "--heuristic" in args
    args = [a for a in args if a != "--heuristic"]

    if "--batch" in args:
        asyncio.run(run_batch(use_heuristic))
        return

    if not args:
        print(__doc__)
        sys.exit(0)

    prompt = " ".join(args)

    async def _run():
        result = await analyze_one(prompt, use_heuristic)
        print(json.dumps(result, indent=2))

    asyncio.run(_run())


if __name__ == "__main__":
    main()
