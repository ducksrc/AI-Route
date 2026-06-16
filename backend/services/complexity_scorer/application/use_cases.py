from services.complexity_scorer.domain.entities import ComplexityScore
from services.complexity_scorer.domain.interfaces import IComplexityScorer


class ScoreComplexityUseCase:
    def __init__(self, scorer: IComplexityScorer):
        self._scorer = scorer

    async def execute(self, prompt: str, domain: str = "general") -> ComplexityScore:
        if not prompt.strip():
            raise ValueError("Prompt must not be empty")
        return await self._scorer.score(prompt, domain)
