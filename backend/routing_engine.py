#!/usr/bin/env python3
"""
Adaptive Routing Engine — Standalone Runner
============================================
Demonstrates the routing formula without starting the server.

Usage
-----
    python routing_engine.py                        # run full demo table
    python routing_engine.py 7 8 5000              # complexity risk tokens
    python routing_engine.py 7 8 5000 --budget low
    python routing_engine.py --interactive

Formula
-------
    score = 0.4 × complexity + 0.4 × risk + 0.2 × context_score

    context_score = min(10, tokens / 20 000 × 10)

Tier bands
----------
    0 – 3  →  SMALL   (llama3, mistral)
    3 – 6  →  MEDIUM  (gemini-flash, gpt-3.5-turbo)
    6 – 10 →  LARGE   (claude-sonnet-4-6, gpt-4o, gemini-pro)
"""

import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()

from services.routing_engine.infrastructure.model_registry import InMemoryModelRegistry
from services.routing_engine.infrastructure.router import AdaptiveRoutingEngine, BudgetAwareModelSelector
from services.routing_engine.domain.entities import RoutingContext, RoutingScore, MAX_CONTEXT_TOKENS_FOR_SCORE
from services.routing_engine.application.use_cases import RouteRequestUseCase


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_engine() -> RouteRequestUseCase:
    registry = InMemoryModelRegistry()
    selector = BudgetAwareModelSelector()
    engine   = AdaptiveRoutingEngine(registry, selector)
    return RouteRequestUseCase(engine)


def _bar(score: float, width: int = 30) -> str:
    """ASCII progress bar scaled to 0-10."""
    filled = int(score / 10 * width)
    return "█" * filled + "░" * (width - filled)


async def route_one(
    complexity: float,
    risk: float,
    estimated_tokens: int,
    budget: str = "medium",
    label: str = "",
) -> None:
    uc = _make_engine()
    d  = await uc.execute(complexity, risk, estimated_tokens, budget)

    # Recompute context_score locally for display
    ctx_score = round(max(1.0, min(10.0, estimated_tokens / MAX_CONTEXT_TOKENS_FOR_SCORE * 10)), 2)
    score     = d.routing_score

    tier_colors = {"small": "🟢", "medium": "🟡", "large": "🔴"}
    icon = tier_colors.get(d.tier.value, "⚪")

    print()
    if label:
        print(f"  ┌─ {label}")
    print(f"  │  Inputs    complexity={complexity}  risk={risk}  tokens={estimated_tokens}  budget={budget}")
    print(f"  │  Formula   0.4×{complexity} + 0.4×{risk} + 0.2×{ctx_score}")
    print(f"  │             = {d.complexity_component:.3f} + {d.risk_component:.3f} + {d.context_component:.3f}")
    print(f"  │  Score     {score:.3f}  {_bar(score)}")
    print(f"  │  Tier      {icon}  {d.tier.value.upper()}")
    print(f"  └→ Model     {d.selected_model}  ({d.provider})")
    if d.alternatives:
        alts = "  |  ".join(f"{a['tier'].upper()}: {a['model']}" for a in d.alternatives)
        print(f"     Alts     {alts}")


# ── Demo table ────────────────────────────────────────────────────────────────

DEMO_CASES: list[tuple[float, float, int, str, str]] = [
    # complexity  risk  tokens  budget  label
    (1.0,  1.0,   80,   "low",    "Translate 'hello' to Spanish"),
    (2.5,  1.5,  150,   "low",    "Fix grammar in a sentence"),
    (3.0,  2.0,  200,   "medium", "Write a Python function to sort a list"),
    (4.5,  3.5,  500,   "medium", "Summarize a 3-page article"),
    (5.0,  5.0, 1_200,  "medium", "Build a FastAPI CRUD endpoint"),
    (5.5,  6.5, 2_000,  "medium", "Debug async race condition in Python"),
    (6.5,  4.0, 8_000,  "medium", "Analyze 8k-token dataset for trends"),
    (7.0,  7.0, 3_000,  "high",   "Design a rate-limiting microservice"),
    (8.5,  6.0, 5_000,  "high",   "Review OAuth2 implementation for vulns"),
    (9.0,  9.0, 1_500,  "high",   "Prescribe medication for a patient"),
    (9.5,  9.5, 12_000, "high",   "Architect HIPAA-compliant SaaS platform"),
    (10.0, 10.0, 20_000,"high",   "Draft binding legal contract + tax advice"),
]


async def run_demo():
    print("=" * 68)
    print("  ADAPTIVE ROUTING ENGINE — DEMO")
    print("  Formula: score = 0.4×complexity + 0.4×risk + 0.2×context_score")
    print("  Bands:   0-3 → SMALL  |  3-6 → MEDIUM  |  6-10 → LARGE")
    print("=" * 68)

    for complexity, risk, tokens, budget, label in DEMO_CASES:
        await route_one(complexity, risk, tokens, budget, label)

    print()
    print("=" * 68)
    print("  BAND EDGE CASES")
    print("=" * 68)
    edges = [
        (1.0, 1.0,    1, "medium", "minimum possible score"),
        (3.75, 3.75, 200, "medium", "just above SMALL→MEDIUM boundary (3.0)"),
        (7.5,  7.5,  200, "medium", "just above MEDIUM→LARGE boundary (6.0)"),
        (10.0, 10.0, 20_000, "high", "maximum possible score"),
    ]
    for complexity, risk, tokens, budget, label in edges:
        await route_one(complexity, risk, tokens, budget, label)

    print()


# ── Interactive mode ──────────────────────────────────────────────────────────

async def run_interactive():
    print("\nAdaptive Routing Engine — Interactive Mode")
    print("Type 'quit' to exit\n")
    uc = _make_engine()
    while True:
        try:
            raw = input("complexity risk tokens [budget=medium]: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if raw.lower() in {"quit", "exit", "q"}:
            break
        parts = raw.split()
        if len(parts) < 3:
            print("  Need at least 3 values: complexity risk tokens")
            continue
        try:
            c, r, t = float(parts[0]), float(parts[1]), int(parts[2])
            b = parts[3] if len(parts) > 3 else "medium"
            await route_one(c, r, t, b)
        except ValueError as e:
            print(f"  Error: {e}")
    print("Goodbye.")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    args = sys.argv[1:]

    if "--interactive" in args:
        asyncio.run(run_interactive())
        return

    if not args:
        asyncio.run(run_demo())
        return

    # python routing_engine.py <complexity> <risk> <tokens> [--budget low|medium|high]
    budget = "medium"
    if "--budget" in args:
        idx = args.index("--budget")
        budget = args[idx + 1]
        args = [a for a in args if a not in ("--budget", budget)]

    if len(args) < 3:
        print("Usage: python routing_engine.py <complexity> <risk> <tokens> [--budget low|medium|high]")
        sys.exit(1)

    try:
        c, r, t = float(args[0]), float(args[1]), int(args[2])
    except ValueError:
        print("complexity and risk must be floats, tokens must be an integer")
        sys.exit(1)

    asyncio.run(route_one(c, r, t, budget))


if __name__ == "__main__":
    main()
