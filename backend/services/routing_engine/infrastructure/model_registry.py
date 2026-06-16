from typing import List, Optional
from services.routing_engine.domain.entities import ModelCandidate, ModelTier
from services.routing_engine.domain.interfaces import IModelRegistry
from shared.config import get_settings


def _build_default_models(settings) -> List[ModelCandidate]:
    """Build model list from settings so .env controls the registry."""
    return [
        # ── SMALL tier ────────────────────────────────────────────────────────
        ModelCandidate(
            name=settings.OPENAI_MODEL_SMALL,
            provider="openai",
            tier=ModelTier.SMALL,
            cost_per_1k_tokens=0.0,
            avg_latency_ms=1_200,
            historical_success_rate=0.90,
            max_context_tokens=128_000,
        ),
        # ── MEDIUM tier ───────────────────────────────────────────────────────
        ModelCandidate(
            name=settings.OPENAI_MODEL_MEDIUM,
            provider="openai",
            tier=ModelTier.MEDIUM,
            cost_per_1k_tokens=0.000150,
            avg_latency_ms=1_000,
            historical_success_rate=0.94,
            max_context_tokens=128_000,
        ),
        # ── LARGE tier ────────────────────────────────────────────────────────
        ModelCandidate(
            name=settings.OPENAI_MODEL_LARGE,
            provider="openai",
            tier=ModelTier.LARGE,
            cost_per_1k_tokens=0.005,
            avg_latency_ms=3_500,
            historical_success_rate=0.97,
            max_context_tokens=128_000,
        ),
    ]


class InMemoryModelRegistry(IModelRegistry):
    """
    Model registry driven by settings (.env).
    Update OPENAI_MODEL_SMALL / MEDIUM / LARGE in .env to swap models
    without touching code.  Supports runtime add/remove via register()/deregister().
    """

    def __init__(self):
        settings = get_settings()
        self._models: List[ModelCandidate] = _build_default_models(settings)

    # ── Dynamic registration ──────────────────────────────────────────────────

    def register(self, model: ModelCandidate) -> None:
        """Add or replace a model at runtime."""
        self._models = [m for m in self._models if m.name != model.name]
        self._models.append(model)

    def deregister(self, name: str) -> None:
        """Remove a model by name."""
        self._models = [m for m in self._models if m.name != name]

    def set_active(self, name: str, active: bool) -> None:
        """Enable/disable a model without removing it."""
        for m in self._models:
            if m.name == name:
                m.is_active = active

    # ── IModelRegistry interface ──────────────────────────────────────────────

    def get_active_models(self) -> List[ModelCandidate]:
        return [m for m in self._models if getattr(m, 'is_active', True)]

    def get_model(self, name: str) -> Optional[ModelCandidate]:
        for m in self._models:
            if m.name == name:
                return m
        return None

    def get_models_by_tier(self, tier: ModelTier) -> List[ModelCandidate]:
        return [m for m in self._models if m.tier == tier and getattr(m, 'is_active', True)]
