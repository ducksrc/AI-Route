from abc import ABC, abstractmethod
from typing import List
from .entities import ModelCandidate, ModelTier, RoutingContext, RoutingDecision


class IModelRegistry(ABC):
    """Provides the list of available model candidates."""

    @abstractmethod
    def get_active_models(self) -> List[ModelCandidate]:
        ...

    @abstractmethod
    def get_model(self, name: str) -> ModelCandidate | None:
        ...

    @abstractmethod
    def get_models_by_tier(self, tier: ModelTier) -> List[ModelCandidate]:
        ...


class IModelSelector(ABC):
    """
    Given a target tier and the routing context, picks the single best
    model within that tier.
    """

    @abstractmethod
    def select(
        self,
        tier: ModelTier,
        context: RoutingContext,
        candidates: List[ModelCandidate],
    ) -> ModelCandidate:
        ...


class IRoutingEngine(ABC):
    """
    Core routing contract.
    Takes a RoutingContext, applies the scoring formula, returns a RoutingDecision.
    """

    @abstractmethod
    async def route(self, context: RoutingContext) -> RoutingDecision:
        ...
