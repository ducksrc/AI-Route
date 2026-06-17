from typing import List, Optional
from services.routing_engine.domain.entities import ModelCandidate, ModelTier
from services.routing_engine.domain.interfaces import IModelRegistry
from shared.config import get_settings


def _build_models() -> List[ModelCandidate]:
    """Builds the routing catalog from the env-configured model slots.

    Asymmetric by design — task coverage per tier differs. The router picks a
    tier from the complexity/risk score, then the model in that tier whose
    task_types match (escalating tiers if none match). Only enabled slots
    (non-blank env values) are included.

    - SMALL  : cheap GitHub Models for simple, low-risk prompts.
    - MEDIUM : a GitHub Models workhorse (gpt-4o) for moderate complexity.
    - LARGE  : Anthropic Claude for complex / high-risk prompts.
    - Ollama : optional local model, added to SMALL when OLLAMA_ENABLED.
    """
    s = get_settings()
    models: List[ModelCandidate] = []

    # ── SMALL tier — cheap GitHub Models ─────────────────────────────────────
    if s.GH_SMALL_MODEL_A:
        models.append(ModelCandidate(
            name=s.GH_SMALL_MODEL_A,
            provider="github",
            tier=ModelTier.SMALL,
            cost_per_1k_tokens=0.00015,
            avg_latency_ms=900,
            historical_success_rate=0.93,
            max_context_tokens=128_000,
            task_types=["question_answering", "summarization",
                        "classification", "other"],
        ))
    if s.GH_SMALL_MODEL_B:
        models.append(ModelCandidate(
            name=s.GH_SMALL_MODEL_B,
            provider="github",
            tier=ModelTier.SMALL,
            cost_per_1k_tokens=0.0001,
            avg_latency_ms=1_000,
            historical_success_rate=0.90,
            max_context_tokens=128_000,
            task_types=["translation", "creative_writing"],
        ))
    if s.OLLAMA_ENABLED and s.OLLAMA_MODEL:
        models.append(ModelCandidate(
            name=s.OLLAMA_MODEL,
            provider="ollama",
            tier=ModelTier.SMALL,
            cost_per_1k_tokens=0.0,
            avg_latency_ms=1_500,
            historical_success_rate=0.85,
            max_context_tokens=8_192,
            task_types=["other", "question_answering"],
        ))

    # ── MEDIUM tier — GitHub Models workhorse (gpt-4o) ───────────────────────
    if s.GH_MEDIUM_MODEL:
        models.append(ModelCandidate(
            name=s.GH_MEDIUM_MODEL,
            provider="github",
            tier=ModelTier.MEDIUM,
            cost_per_1k_tokens=0.005,
            avg_latency_ms=2_000,
            historical_success_rate=0.96,
            max_context_tokens=128_000,
            task_types=["code_generation", "data_analysis", "summarization",
                        "classification", "question_answering", "translation"],
        ))

    # ── LARGE tier — Anthropic Claude (only if an API key is configured) ─────
    # Without a key the connector cannot run, so we keep Claude out of the
    # catalog entirely — otherwise the router would pick it and every request
    # would silently fall back to a smaller model.
    claude_enabled = bool(s.ANTHROPIC_API_KEY)
    if claude_enabled and s.ANTHROPIC_MODEL_SONNET:
        models.append(ModelCandidate(
            name=s.ANTHROPIC_MODEL_SONNET,
            provider="anthropic",
            tier=ModelTier.LARGE,
            cost_per_1k_tokens=0.003,
            avg_latency_ms=2_500,
            historical_success_rate=0.97,
            max_context_tokens=200_000,
            task_types=["code_generation", "creative_writing",
                        "data_analysis", "summarization"],
        ))
    if claude_enabled and s.ANTHROPIC_MODEL_OPUS:
        models.append(ModelCandidate(
            name=s.ANTHROPIC_MODEL_OPUS,
            provider="anthropic",
            tier=ModelTier.LARGE,
            cost_per_1k_tokens=0.015,
            avg_latency_ms=4_000,
            historical_success_rate=0.98,
            max_context_tokens=200_000,
            task_types=["system_design", "math_reasoning",
                        "code_generation", "creative_writing"],
        ))

    return models


class InMemoryModelRegistry(IModelRegistry):
    """In-memory registry of model candidates, built from the env catalog.

    In production this would be backed by the `models` DB table,
    updated live from telemetry (avg_latency_ms, historical_success_rate).
    """

    _MODELS: List[ModelCandidate] = _build_models()

    def get_active_models(self) -> List[ModelCandidate]:
        return list(self._MODELS)

    def get_model(self, name: str) -> Optional[ModelCandidate]:
        for m in self._MODELS:
            if m.name == name:
                return m
        return None

    def get_models_by_tier(self, tier: ModelTier) -> List[ModelCandidate]:
        return [m for m in self._MODELS if m.tier == tier]

