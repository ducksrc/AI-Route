from services.confidence_evaluator.domain.entities import ConfidenceResult, EscalationAction
from services.confidence_evaluator.domain.interfaces import IConfidenceEvaluator
from services.routing_engine.domain.entities import ModelTier
from services.routing_engine.domain.interfaces import IModelRegistry
from model_connectors.base import LLMResponse
from model_connectors.connector_factory import get_connector

# Numeric ranking so we can compare tiers (SMALL < MEDIUM < LARGE).
_TIER_RANK = {ModelTier.SMALL: 0, ModelTier.MEDIUM: 1, ModelTier.LARGE: 2}


class EvaluateAndEscalateUseCase:
    """
    Confidence-driven escalation, tier-aware against the live model registry.

    For each response we evaluate confidence and act on the result:
      - RETURN       (> 85)  → response is good enough, return it.
      - RETRY        (70-85) → re-run the SAME model once; keep the better answer.
      - ESCALATE     (50-70) → re-run on the next higher-tier model available.
      - HUMAN_REVIEW (< 50)  → flag and return with low-confidence metadata.

    Escalation targets are derived from the registry, so we only ever escalate
    to a model that is actually configured. If nothing higher exists, we return
    the best response we have (was_escalated stays False).
    """

    def __init__(self, evaluator: IConfidenceEvaluator, registry: IModelRegistry):
        self._evaluator = evaluator
        self._registry = registry

    async def execute(
        self,
        prompt: str,
        initial_response: LLMResponse,
        max_escalations: int = 2,
    ) -> tuple[LLMResponse, ConfidenceResult, bool]:
        """Returns (final_response, confidence_result, was_escalated)."""

        current_response = initial_response
        escalated = False
        tried_models = [initial_response.model]
        retried_models: set[str] = set()

        confidence = await self._evaluator.evaluate(
            prompt, current_response.text, current_response.model
        )

        # Hard cap on total attempts as a safety net; the per-model guards below
        # already guarantee termination.
        max_attempts = max_escalations + 2
        for _ in range(max_attempts):
            action = confidence.action

            # Good enough, or needs a human — stop here.
            if action in (EscalationAction.RETURN, EscalationAction.HUMAN_REVIEW):
                break

            # ── RETRY: re-run the SAME model at most once ────────────────────
            if action == EscalationAction.RETRY:
                if current_response.model in retried_models:
                    break  # already retried this model — accept current answer
                retried_models.add(current_response.model)
                retry_resp = await self._safe_generate(current_response.model, prompt)
                if retry_resp is not None:
                    retry_conf = await self._evaluator.evaluate(
                        prompt, retry_resp.text, retry_resp.model
                    )
                    # Keep the retry only if it is at least as confident.
                    if retry_conf.score >= confidence.score:
                        current_response, confidence = retry_resp, retry_conf
                continue

            # ── ESCALATE: move to the next higher-tier model ─────────────────
            next_model = self._next_escalation_model(tried_models)
            if next_model is None:
                break  # nothing larger is configured — return best effort
            tried_models.append(next_model)
            esc_resp = await self._safe_generate(next_model, prompt)
            if esc_resp is None:
                continue  # that model failed; try the next higher one
            current_response = esc_resp
            escalated = True
            confidence = await self._evaluator.evaluate(
                prompt, current_response.text, current_response.model
            )

        return current_response, confidence, escalated

    async def _safe_generate(self, model_name: str, prompt: str) -> LLMResponse | None:
        """Generate on a model, returning None instead of raising on failure."""
        try:
            connector = get_connector(model_name)
            return await connector.generate(prompt)
        except Exception:
            return None

    def _next_escalation_model(self, tried: list[str]) -> str | None:
        """The cheapest configured model in a strictly higher tier than any
        model already tried. Returns None when no higher tier is available."""
        models = self._registry.get_active_models()

        tried_ranks = [_TIER_RANK[m.tier] for m in models if m.name in tried]
        current_rank = max(tried_ranks) if tried_ranks else -1

        candidates = [
            m for m in models
            if _TIER_RANK[m.tier] > current_rank and m.name not in tried
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda m: (_TIER_RANK[m.tier], m.cost_per_1k_tokens))
        return candidates[0].name
