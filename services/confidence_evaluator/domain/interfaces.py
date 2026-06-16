from abc import ABC, abstractmethod
from .entities import ConfidenceResult


class IConfidenceEvaluator(ABC):
    @abstractmethod
    async def evaluate(
        self,
        prompt: str,
        response_text: str,
        model_name: str,
    ) -> ConfidenceResult:
        ...
