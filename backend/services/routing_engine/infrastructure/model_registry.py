from typing import List, Optional
from services.routing_engine.domain.entities import ModelCandidate, ModelTier
from services.routing_engine.domain.interfaces import IModelRegistry


class InMemoryModelRegistry(IModelRegistry):
    """
    Static in-memory registry of all model candidates.
    In production this would be backed by the `models` DB table,
    updated live from telemetry (avg_latency_ms, historical_success_rate).
    """

    _MODELS: List[ModelCandidate] = [
        # ── SMALL tier  (GitHub Models — free via PAT) ───────────────────────
        ModelCandidate(
            name="gpt-4o-mini",
            provider="openai",
            tier=ModelTier.SMALL,
            cost_per_1k_tokens=0.000150,
            avg_latency_ms=800,
            historical_success_rate=0.93,
            max_context_tokens=128_000,
        ),
        ModelCandidate(
            name="meta-llama-3-3-70b",
            provider="openai",
            tier=ModelTier.SMALL,
            cost_per_1k_tokens=0.0,
            avg_latency_ms=1_200,
            historical_success_rate=0.90,
            max_context_tokens=128_000,
        ),
        # ── MEDIUM tier  (GitHub Models — free via PAT) ───────────────────────
        ModelCandidate(
            name="gpt-4o-mini",
            provider="openai",
            tier=ModelTier.MEDIUM,
            cost_per_1k_tokens=0.000150,
            avg_latency_ms=1_000,
            historical_success_rate=0.94,
            max_context_tokens=128_000,
        ),
        # ── LARGE tier  (GitHub Models — free via PAT) ────────────────────────
        ModelCandidate(
            name="gpt-4o",
            provider="openai",
            tier=ModelTier.LARGE,
            cost_per_1k_tokens=0.005,
            avg_latency_ms=3_500,
            historical_success_rate=0.97,
            max_context_tokens=128_000,
        ),
    ]

    def get_active_models(self) -> List[ModelCandidate]:
        return list(self._MODELS)

    def get_model(self, name: str) -> Optional[ModelCandidate]:
        for m in self._MODELS:
            if m.name == name:
                return m
        return None

    def get_models_by_tier(self, tier: ModelTier) -> List[ModelCandidate]:
        return [m for m in self._MODELS if m.tier == tier]
