from abc import ABC, abstractmethod
from .entities import PromptAnalysis


class IPromptAnalyzer(ABC):
    @abstractmethod
    async def analyze(self, prompt: str) -> PromptAnalysis:
        """
        Analyze a raw prompt.
        Returns PromptAnalysis with task_type, complexity (1-10),
        risk (1-10), and estimated_tokens.
        LLM determines the first three; tiktoken counts the tokens.
        """
        ...
