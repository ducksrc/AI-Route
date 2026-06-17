from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum


class ModelTier(str, Enum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


# ── Tier band boundaries (inclusive lower, exclusive upper) ───────────────────
#   Score = 0.4 × complexity + 0.4 × risk + 0.2 × context_score
#
#   0.0 – 3.0  →  SMALL
#   3.0 – 6.0  →  MEDIUM
#   6.0 – 10.0 →  LARGE

TIER_BANDS: list[tuple[float, float, ModelTier]] = [
    (0.0, 3.0, ModelTier.SMALL),
    (3.0, 6.0, ModelTier.MEDIUM),
    (6.0, 10.01, ModelTier.LARGE),   # 10.01 so score==10 lands in LARGE
]

# Tokens above this value saturate the context score at 10.0
MAX_CONTEXT_TOKENS_FOR_SCORE: int = 20_000


@dataclass
class ModelCandidate:
    name: str
    provider: str
    tier: ModelTier
    cost_per_1k_tokens: float
    avg_latency_ms: int
    historical_success_rate: float   # 0.0 – 1.0
    max_context_tokens: int = 8_192

    # Task categories this model is well suited for (matches the analyzer's
    # task_type labels). An empty list means the model is a generalist and is
    # eligible for every task type.
    task_types: List[str] = field(default_factory=list)

    # Filled in during scoring
    routing_score: float = 0.0


@dataclass
class RoutingContext:
    """
    Raw inputs to the routing formula.
    complexity and risk are on a 1-10 scale (from the Prompt Analyzer).
    estimated_tokens is the exact tiktoken count (converted to 1-10 internally).
    """
    complexity: float        # 1.0 – 10.0
    risk: float              # 1.0 – 10.0
    estimated_tokens: int    # raw token count
    budget: str = "medium"   # low / medium / high  (used by model selector)
    task_type: Optional[str] = None   # analyzer task category (used to filter candidates)

    @property
    def context_score(self) -> float:
        """Normalize token count to 1.0 – 10.0 for the routing formula."""
        raw = self.estimated_tokens / MAX_CONTEXT_TOKENS_FOR_SCORE * 10.0
        return round(max(1.0, min(10.0, raw)), 2)


@dataclass(frozen=True)
class RoutingScore:
    """
    Breakdown of the single routing score that determines the tier.

        score = 0.4 × complexity + 0.4 × risk + 0.2 × context_score
    """
    complexity: float
    risk: float
    context_score: float
    score: float         # final weighted value (0-10)
    tier: ModelTier      # derived from score band

    @classmethod
    def compute(cls, context: RoutingContext) -> "RoutingScore":
        c = max(1.0, min(10.0, context.complexity))
        r = max(1.0, min(10.0, context.risk))
        x = context.context_score

        score = round(0.4 * c + 0.4 * r + 0.2 * x, 3)
        score = max(0.0, min(10.0, score))

        tier = ModelTier.LARGE  # default
        for lo, hi, t in TIER_BANDS:
            if lo <= score < hi:
                tier = t
                break

        return cls(
            complexity=c,
            risk=r,
            context_score=x,
            score=score,
            tier=tier,
        )


@dataclass
class RoutingDecision:
    selected_model: str
    provider: str
    tier: ModelTier
    routing_score: float           # the 0-10 composite score
    complexity_component: float    # 0.4 × complexity
    risk_component: float          # 0.4 × risk
    context_component: float       # 0.2 × context_score
    reason: str
    alternatives: List[dict] = field(default_factory=list)
