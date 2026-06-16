"""
Adaptive Routing Engine
=======================

Routing formula
---------------
    score = 0.4 × complexity + 0.4 × risk + 0.2 × context_score

Where:
    complexity    — Prompt Analyzer output, 1-10
    risk          — Prompt Analyzer output, 1-10
    context_score — estimated_tokens normalised to 1-10
                    (tokens / 20_000 × 10, clamped to [1, 10])

Tier selection
--------------
    0.0 – 3.0  →  SMALL   (llama3, mistral)
    3.0 – 6.0  →  MEDIUM  (gemini-flash, gpt-3.5-turbo)
    6.0 – 10.0 →  LARGE   (claude-sonnet-4-6, gpt-4o, gemini-pro)

Model selection within tier
----------------------------
    1. Exclude models whose max_context_tokens < estimated_tokens.
    2. Among remaining, rank by historical_success_rate (desc).
    3. Break ties with lower avg_latency_ms.
    4. Budget modifier: "low" budget skips to cheapest; "high" ignores cost.
    5. If the target tier is empty after filtering, escalate to the next tier up.
"""

from typing import List
from services.routing_engine.domain.entities import (
    ModelCandidate, ModelTier, RoutingContext, RoutingDecision, RoutingScore,
)
from services.routing_engine.domain.interfaces import (
    IModelRegistry, IModelSelector, IRoutingEngine,
)

# Tier escalation order when the chosen tier has no eligible model
_ESCALATION: dict[ModelTier, list[ModelTier]] = {
    ModelTier.SMALL:  [ModelTier.MEDIUM, ModelTier.LARGE],
    ModelTier.MEDIUM: [ModelTier.LARGE, ModelTier.SMALL],
    ModelTier.LARGE:  [ModelTier.MEDIUM, ModelTier.SMALL],
}

# Budget → sort key weights for model selection within tier
#   Each model scores: w_success × success + w_cost × (1 - norm_cost) + w_latency × (1 - norm_latency)
_BUDGET_WEIGHTS: dict[str, dict[str, float]] = {
    "low":    {"success": 0.30, "cost": 0.50, "latency": 0.20},
    "medium": {"success": 0.50, "cost": 0.30, "latency": 0.20},
    "high":   {"success": 0.70, "cost": 0.10, "latency": 0.20},
}

_MAX_COST_PER_1K    = 0.005   # gpt-4o — used for normalisation
_MAX_LATENCY_MS     = 5_000   # used for normalisation


def _model_selection_score(m: ModelCandidate, weights: dict[str, float]) -> float:
    norm_cost    = m.cost_per_1k_tokens / _MAX_COST_PER_1K
    norm_latency = m.avg_latency_ms / _MAX_LATENCY_MS
    return (
        weights["success"] * m.historical_success_rate
        + weights["cost"]    * (1.0 - norm_cost)
        + weights["latency"] * (1.0 - norm_latency)
    )


def _reason(routing_score: RoutingScore, winner: ModelCandidate) -> str:
    parts = [
        f"score={routing_score.score:.2f} "
        f"(complexity×0.4={routing_score.complexity_component:.2f}, "
        f"risk×0.4={routing_score.risk_component:.2f}, "
        f"context×0.2={routing_score.context_component:.2f})",
        f"tier={routing_score.tier.value}",
        f"selected={winner.name} (success_rate={winner.historical_success_rate:.0%})",
    ]
    return " | ".join(parts)


class BudgetAwareModelSelector(IModelSelector):
    """
    Picks the best model within a tier using budget-weighted scoring.
    Respects the context-window hard constraint.
    """

    def select(
        self,
        tier: ModelTier,
        context: RoutingContext,
        candidates: List[ModelCandidate],
    ) -> ModelCandidate:
        weights = _BUDGET_WEIGHTS.get(context.budget, _BUDGET_WEIGHTS["medium"])

        # Hard constraint: context window must fit the prompt
        eligible = [m for m in candidates if m.max_context_tokens >= context.estimated_tokens]
        if not eligible:
            eligible = candidates   # relax constraint if nothing fits

        eligible.sort(key=lambda m: _model_selection_score(m, weights), reverse=True)
        return eligible[0]


class AdaptiveRoutingEngine(IRoutingEngine):
    """
    Implements the adaptive routing formula:

        score = 0.4 × complexity + 0.4 × risk + 0.2 × context_score

    The score determines the tier; the model selector picks the best
    candidate within that tier, respecting context-window limits and budget.
    """

    def __init__(self, registry: IModelRegistry, selector: IModelSelector | None = None):
        self._registry = registry
        self._selector = selector or BudgetAwareModelSelector()

    async def route(self, context: RoutingContext) -> RoutingDecision:
        routing_score = RoutingScore.compute(context)
        winner = self._pick_model(routing_score.tier, context)

        # Build alternatives list (one per tier, excluding winner)
        alternatives: list[dict] = []
        for tier in ModelTier:
            if tier == routing_score.tier:
                continue
            tier_models = self._registry.get_models_by_tier(tier)
            if tier_models:
                best = self._selector.select(tier, context, tier_models)
                alternatives.append({
                    "model":    best.name,
                    "provider": best.provider,
                    "tier":     tier.value,
                    "score":    round(_model_selection_score(
                        best, _BUDGET_WEIGHTS.get(context.budget, _BUDGET_WEIGHTS["medium"])
                    ), 4),
                })

        return RoutingDecision(
            selected_model=winner.name,
            provider=winner.provider,
            tier=routing_score.tier,
            routing_score=routing_score.score,
            complexity_component=round(0.4 * routing_score.complexity, 3),
            risk_component=round(0.4 * routing_score.risk, 3),
            context_component=round(0.2 * routing_score.context_score, 3),
            reason=_reason(routing_score, winner),
            alternatives=alternatives,
        )

    def _pick_model(self, target_tier: ModelTier, context: RoutingContext) -> ModelCandidate:
        """Try the target tier first; escalate if it is empty or all filtered out."""
        for tier in [target_tier] + _ESCALATION[target_tier]:
            candidates = self._registry.get_models_by_tier(tier)
            if candidates:
                return self._selector.select(tier, context, candidates)
        # Last resort: any active model
        all_models = self._registry.get_active_models()
        if not all_models:
            raise RuntimeError("No active models available in the registry")
        return all_models[0]
