import time
from typing import Optional
import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential

from model_connectors.base import BaseModelConnector, LLMResponse
from shared.config import get_settings
from shared.exceptions import ProviderUnavailableError

settings = get_settings()


class GeminiConnector(BaseModelConnector):
    provider = "gemini"
    cost_per_input_token = 0.000075   # gemini-1.5-flash per 1k
    cost_per_output_token = 0.0003

    def __init__(self, model: Optional[str] = None):
        self.model_name = model or settings.GEMINI_MODEL_SMALL
        genai.configure(api_key=settings.GEMINI_API_KEY)
        self._model = genai.GenerativeModel(self.model_name)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, min=0.5, max=4))
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> LLMResponse:
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

        generation_config = genai.types.GenerationConfig(
            max_output_tokens=max_tokens,
            temperature=temperature,
        )

        try:
            start = time.monotonic()
            response = await self._model.generate_content_async(
                full_prompt,
                generation_config=generation_config,
            )
            latency_ms = int((time.monotonic() - start) * 1000)

            text = response.text or ""
            # Gemini token counts come from usage_metadata
            usage = response.usage_metadata
            prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
            completion_tokens = getattr(usage, "candidates_token_count", 0) or 0

            return LLMResponse(
                text=text,
                model=self.model_name,
                provider=self.provider,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_ms=latency_ms,
                cost_usd=self._estimate_cost(prompt_tokens, completion_tokens),
            )
        except Exception as e:
            raise ProviderUnavailableError(self.provider) from e
