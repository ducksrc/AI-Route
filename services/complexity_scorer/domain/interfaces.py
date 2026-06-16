from abc import ABC, abstractmethod
from .entities import ComplexityScore


class IComplexityScorer(ABC):
    @abstractmethod
    async def score(self, prompt: str, domain: str = "general") -> ComplexityScore:
        ...
