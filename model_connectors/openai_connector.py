import time
from typing import Optional
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from model_connectors.base import BaseModelConnector, LLMResponse
from shared.config import get_settings
from shared.exceptions import ProviderUnavailableError

settings = get_settings()


class OpenAIConnector(BaseModelConnector):
    provider = "openai"
    cost_per_input_token = 0.005   # gpt-4o pricing per 1k
    cost_per_output_token = 0.015

    def __init__(self, model: Optional[str] = None):
        self.model_name = model or settings.OPENAI_MODEL_LARGE
        self._client = AsyncOpenAI(
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> LLMResponse:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            start = time.monotonic()
            response = await self._client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            latency_ms = int((time.monotonic() - start) * 1000)

            usage = response.usage
            return LLMResponse(
                text=response.choices[0].message.content or "",
                model=self.model_name,
                provider=self.provider,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                latency_ms=latency_ms,
                cost_usd=self._estimate_cost(usage.prompt_tokens, usage.completion_tokens),
            )
        except Exception as e:
            raise ProviderUnavailableError(self.provider) from e
