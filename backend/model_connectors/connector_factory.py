from model_connectors.base import BaseModelConnector
from model_connectors.openai_connector import OpenAIConnector
from model_connectors.ollama_connector import OllamaConnector
from model_connectors.claude_connector import ClaudeConnector
from shared.config import get_settings
from shared.exceptions import InvalidModelError

settings = get_settings()


def _build_registry() -> dict[str, tuple]:
    """Maps model name → (connector class, concrete model string).

    Built from the env-configured catalog so the router only ever selects
    models that are actually wired up. GitHub Models all go through the
    OpenAI-compatible connector; Claude uses the Anthropic API.
    """
    s = get_settings()
    reg: dict[str, tuple] = {}

    # GitHub Models (OpenAI-compatible endpoint + PAT)
    for model_id in (s.GH_SMALL_MODEL_A, s.GH_SMALL_MODEL_B, s.GH_MEDIUM_MODEL):
        if model_id:
            reg[model_id] = (OpenAIConnector, model_id)

    # Anthropic Claude (separate API — only when a key is configured)
    if s.ANTHROPIC_API_KEY:
        if s.ANTHROPIC_MODEL_SONNET:
            reg[s.ANTHROPIC_MODEL_SONNET] = (ClaudeConnector, s.ANTHROPIC_MODEL_SONNET)
        if s.ANTHROPIC_MODEL_OPUS:
            reg[s.ANTHROPIC_MODEL_OPUS] = (ClaudeConnector, s.ANTHROPIC_MODEL_OPUS)

    # Local Ollama (optional)
    if s.OLLAMA_ENABLED and s.OLLAMA_MODEL:
        reg[s.OLLAMA_MODEL] = (OllamaConnector, s.OLLAMA_MODEL)

    return reg


_REGISTRY: dict[str, tuple] = _build_registry()


def get_connector(model_name: str) -> BaseModelConnector:
    entry = _REGISTRY.get(model_name)
    if not entry:
        raise InvalidModelError(model_name)
    cls, model = entry
    return cls(model=model)


def get_fallback_chain(model_name: str) -> list[BaseModelConnector]:
    """Returns ordered fallback connectors when the primary model fails.

    Connectors that cannot be instantiated (e.g. a provider whose API key is
    not configured) are skipped so the chain stays usable.
    """
    all_models = list(_REGISTRY.keys())
    start = all_models.index(model_name) if model_name in all_models else 0
    chain = all_models[start + 1:] + all_models[:start]
    connectors: list[BaseModelConnector] = []
    for m in chain:
        try:
            connectors.append(get_connector(m))
        except Exception:
            continue
    return connectors
