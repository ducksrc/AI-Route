from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: int
    cost_usd: float


class BaseModelConnector(ABC):
    """
    Common interface every model adapter must implement.
    generate() is the single method the routing layer calls.
    """

    provider: str = ""
    model_name: str = ""
    cost_per_input_token: float = 0.0
    cost_per_output_token: float = 0.0

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> LLMResponse:
        ...

    def _estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.cost_per_input_token / 1000
            + completion_tokens * self.cost_per_output_token / 1000
        )
