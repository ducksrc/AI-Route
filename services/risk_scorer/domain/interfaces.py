from abc import ABC, abstractmethod
from .entities import RiskScore


class IRiskScorer(ABC):
    @abstractmethod
    async def score(self, prompt: str, domain: str = "general") -> RiskScore:
        ...
