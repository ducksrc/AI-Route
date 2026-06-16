from services.confidence_evaluator.domain.entities import ConfidenceResult, EscalationAction
from services.confidence_evaluator.domain.interfaces import IConfidenceEvaluator
from model_connectors.base import LLMResponse
from model_connectors.connector_factory import get_connector

# Tier escalation path: small → medium → large
ESCALATION_PATH = [
    "llama3",
    "gemini-1.5-flash",
    "claude-sonnet-4-6",
]


class EvaluateAndEscalateUseCase:
    """
    1. Evaluate confidence of the initial response.
    2. If action == RETRY   → re-run on same model.
    3. If action == ESCALATE → escalate to next model in hierarchy.
    4. If action == RETURN   → pass response back immediately.
    5. If action == HUMAN_REVIEW → flag and return with low-confidence metadata.
    """

    def __init__(self, evaluator: IConfidenceEvaluator):
        self._evaluator = evaluator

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

        for _ in range(max_escalations + 1):
            confidence = await self._evaluator.evaluate(
                prompt,
                current_response.text,
                current_response.model,
            )

            if confidence.action == EscalationAction.RETURN:
                return current_response, confidence, escalated

            if confidence.action == EscalationAction.HUMAN_REVIEW:
                return current_response, confidence, escalated

            # Find next model in escalation path
            next_model = self._next_escalation_model(tried_models)
            if not next_model:
                return current_response, confidence, escalated

            try:
                connector = get_connector(next_model)
                current_response = await connector.generate(prompt)
                tried_models.append(next_model)
                escalated = True
            except Exception:
                continue

        return current_response, confidence, escalated  # type: ignore[possibly-undefined]

    def _next_escalation_model(self, tried: list[str]) -> str | None:
        for model in ESCALATION_PATH:
            if model not in tried:
                return model
        return None
