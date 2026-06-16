from model_connectors.base import BaseModelConnector
from model_connectors.openai_connector import OpenAIConnector
from model_connectors.ollama_connector import OllamaConnector
from shared.exceptions import InvalidModelError

# Maps model name → connector class + optional model string
# All non-Ollama models route through GitHub Models (OpenAI-compatible endpoint)
_REGISTRY: dict[str, tuple] = {
    "gpt-4o-mini":        (OpenAIConnector, "gpt-4o-mini"),
    "gpt-4o":             (OpenAIConnector, "gpt-4o"),
    "meta-llama-3-3-70b": (OpenAIConnector, "meta-llama-3-3-70b-instruct"),
    "llama3":             (OllamaConnector, "llama3"),
    "mistral":            (OllamaConnector, "mistral"),
    # Legacy fallbacks kept for compatibility
    "gpt-3.5-turbo":      (OpenAIConnector, "gpt-4o-mini"),
    "claude-sonnet-4-6":  (OpenAIConnector, "gpt-4o"),
    "gemini-1.5-flash":   (OpenAIConnector, "gpt-4o-mini"),
    "gemini-1.5-pro":     (OpenAIConnector, "gpt-4o"),
}


def get_connector(model_name: str) -> BaseModelConnector:
    entry = _REGISTRY.get(model_name)
    if not entry:
        raise InvalidModelError(model_name)
    cls, model = entry
    return cls(model=model)


def get_fallback_chain(model_name: str) -> list[BaseModelConnector]:
    """Returns ordered fallback connectors when the primary model fails."""
    all_models = list(_REGISTRY.keys())
    start = all_models.index(model_name) if model_name in all_models else 0
    chain = all_models[start + 1:] + all_models[:start]
    return [get_connector(m) for m in chain]
