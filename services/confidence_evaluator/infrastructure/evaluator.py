import re
from services.confidence_evaluator.domain.entities import ConfidenceResult
from services.confidence_evaluator.domain.interfaces import IConfidenceEvaluator

# Patterns that suggest the model is uncertain
UNCERTAINTY_PHRASES = [
    r"\bi (am|\'m) not sure\b",
    r"\bi don\'t (know|have enough)\b",
    r"\buncertain\b",
    r"\bI cannot (confirm|verify)\b",
    r"\bcould be wrong\b",
    r"\bas of my (knowledge|training)\b",
    r"\bmay (not be|be incorrect)\b",
    r"\bplease (consult|verify|check)\b",
    r"\bI (lack|don\'t have) (the |enough )?(information|data|knowledge)\b",
]

# Phrases that suggest hallucination risk
HALLUCINATION_RISK = [
    r"\baccording to .{0,30}(study|research|report)\b",
    r"\bin \d{4}\b",            # year claims — can be fabricated
    r"\bstatistics (show|indicate|suggest)\b",
    r"\b\d+%\b",                # percentage claims
]

# Tier bonuses: larger models score slightly higher by default
MODEL_BASE_SCORES = {
    "llama3": 70.0,
    "mistral": 70.0,
    "gemini-1.5-flash": 78.0,
    "gpt-3.5-turbo": 78.0,
    "claude-sonnet-4-6": 88.0,
    "gpt-4o": 87.0,
    "gemini-1.5-pro": 85.0,
}
DEFAULT_BASE = 75.0


class HeuristicConfidenceEvaluator(IConfidenceEvaluator):
    """
    Evaluates confidence via heuristic signals on the response text.
    No additional API calls — fast and deterministic.

    Signals:
    - Model tier base score
    - Uncertainty phrase count (penalty)
    - Hallucination risk phrase count (penalty)
    - Response length (very short = low confidence)
    - Response structure (headers, code blocks = more confident)
    """

    async def evaluate(
        self,
        prompt: str,
        response_text: str,
        model_name: str,
    ) -> ConfidenceResult:
        base = MODEL_BASE_SCORES.get(model_name, DEFAULT_BASE)
        lower = response_text.lower()
        signals: dict = {"model_base": base}

        # Uncertainty penalty
        uncertainty_hits = sum(
            1 for p in UNCERTAINTY_PHRASES if re.search(p, lower)
        )
        uncertainty_penalty = uncertainty_hits * 5.0
        signals["uncertainty_hits"] = uncertainty_hits

        # Hallucination risk penalty
        hallucination_hits = sum(
            1 for p in HALLUCINATION_RISK if re.search(p, lower)
        )
        hallucination_penalty = hallucination_hits * 3.0
        signals["hallucination_risk_hits"] = hallucination_hits

        # Length signal
        word_count = len(response_text.split())
        if word_count < 20:
            length_penalty = 15.0
        elif word_count < 50:
            length_penalty = 5.0
        else:
            length_penalty = 0.0
        signals["word_count"] = word_count

        # Structure bonus (structured answers tend to be more accurate)
        structure_bonus = 0.0
        if "```" in response_text:
            structure_bonus += 3.0
        if re.search(r"^#{1,3} ", response_text, re.MULTILINE):
            structure_bonus += 2.0
        if re.search(r"^\d+\.", response_text, re.MULTILINE):
            structure_bonus += 2.0
        signals["structure_bonus"] = structure_bonus

        final = base - uncertainty_penalty - hallucination_penalty - length_penalty + structure_bonus
        signals["final_score"] = round(final, 1)

        return ConfidenceResult.from_score(final, signals)
