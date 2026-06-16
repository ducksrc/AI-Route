from services.risk_scorer.domain.entities import RiskScore
from services.risk_scorer.domain.interfaces import IRiskScorer


class ScoreRiskUseCase:
    def __init__(self, scorer: IRiskScorer):
        self._scorer = scorer

    async def execute(self, prompt: str, domain: str = "general") -> RiskScore:
        if not prompt.strip():
            raise ValueError("Prompt must not be empty")
        return await self._scorer.score(prompt, domain)
