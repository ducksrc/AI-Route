import time
from typing import Optional
import httpx
from anthropic import AsyncAnthropic
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from model_connectors.base import BaseModelConnector, LLMResponse
from shared.config import get_settings
from shared.exceptions import ProviderUnavailableError

settings = get_settings()


class ClaudeConnector(BaseModelConnector):
    provider = "anthropic"
    cost_per_input_token = 0.003   # claude-sonnet-4-6 per 1k
    cost_per_output_token = 0.015

    def __init__(self, model: Optional[str] = None):
        self.model_name = model or settings.ANTHROPIC_MODEL
        client_kwargs = {"api_key": settings.ANTHROPIC_API_KEY}
        if settings.ANTHROPIC_BASE_URL:
            client_kwargs["base_url"] = settings.ANTHROPIC_BASE_URL
        # Internal proxies often use a self-signed cert; allow disabling verification.
        if not settings.ANTHROPIC_VERIFY_SSL:
            client_kwargs["http_client"] = httpx.AsyncClient(verify=False)
        self._client = AsyncAnthropic(**client_kwargs)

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
        kwargs = {
            "model": self.model_name,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        try:
            start = time.monotonic()
            response = await self._client.messages.create(**kwargs)
            latency_ms = int((time.monotonic() - start) * 1000)

            text = "".join(
                block.text for block in response.content if hasattr(block, "text")
            )
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens

            return LLMResponse(
                text=text,
                model=self.model_name,
                provider=self.provider,
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                latency_ms=latency_ms,
                cost_usd=self._estimate_cost(input_tokens, output_tokens),
            )
        except Exception as e:
            raise ProviderUnavailableError(self.provider) from e
