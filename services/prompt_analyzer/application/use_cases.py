from services.prompt_analyzer.domain.entities import PromptAnalysis
from services.prompt_analyzer.domain.interfaces import IPromptAnalyzer


class AnalyzePromptUseCase:
    """
    Entry point for the prompt analysis bounded context.

    Validates the raw prompt, delegates to the infrastructure analyzer
    (LLM-backed with heuristic fallback), and returns a clean PromptAnalysis.

    Output contract:
        task_type       — one of 10 fixed task labels
        complexity      — float 1.0-10.0 (LLM-scored)
        risk            — float 1.0-10.0 (LLM-scored)
        estimated_tokens — int (tiktoken cl100k_base, exact)
    """

    def __init__(self, analyzer: IPromptAnalyzer):
        self._analyzer = analyzer

    async def execute(self, prompt: str) -> PromptAnalysis:
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("Prompt must not be empty")
        if len(prompt) > 32_000:
            raise ValueError("Prompt exceeds 32 000 character limit")

        return await self._analyzer.analyze(prompt)
