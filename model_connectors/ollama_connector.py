import time
import httpx
from typing import Optional
from tenacity import retry, stop_after_attempt, wait_exponential

from model_connectors.base import BaseModelConnector, LLMResponse
from shared.config import get_settings
from shared.exceptions import ProviderUnavailableError

settings = get_settings()


class OllamaConnector(BaseModelConnector):
    """Connects to a locally-running Ollama server (Llama, Mistral, etc.)."""

    provider = "ollama"
    cost_per_input_token = 0.0
    cost_per_output_token = 0.0

    def __init__(self, model: Optional[str] = None):
        self.model_name = model or settings.OLLAMA_MODEL
        self._base_url = settings.OLLAMA_BASE_URL

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=0.3, min=0.3, max=2))
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> LLMResponse:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                start = time.monotonic()
                resp = await client.post(
                    f"{self._base_url}/api/generate",
                    json=payload,
                )
                resp.raise_for_status()
                latency_ms = int((time.monotonic() - start) * 1000)

            data = resp.json()
            text = data.get("response", "")
            prompt_tokens = data.get("prompt_eval_count", 0)
            completion_tokens = data.get("eval_count", 0)

            return LLMResponse(
                text=text,
                model=self.model_name,
                provider=self.provider,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_ms=latency_ms,
                cost_usd=0.0,
            )
        except Exception as e:
            raise ProviderUnavailableError(self.provider) from e
