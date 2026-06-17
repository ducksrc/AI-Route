from services.routing_engine.domain.entities import RoutingContext, RoutingDecision
from services.routing_engine.domain.interfaces import IRoutingEngine


class RouteRequestUseCase:
    """
    Entry point for the routing bounded context.

    Accepts the three routing factors, builds a RoutingContext, delegates to
    the engine, and returns a RoutingDecision with a full score breakdown.

    Formula applied by the engine:
        score = 0.4 × complexity + 0.4 × risk + 0.2 × context_score

    Tier mapping:
        0-3   →  SMALL   (llama3, mistral)
        3-6   →  MEDIUM  (gemini-flash, gpt-3.5-turbo)
        6-10  →  LARGE   (claude-sonnet-4-6, gpt-4o, gemini-pro)
    """

    def __init__(self, engine: IRoutingEngine):
        self._engine = engine

    async def execute(
        self,
        complexity: float,
        risk: float,
        estimated_tokens: int,
        budget: str = "medium",
        task_type: str | None = None,
    ) -> RoutingDecision:
        if not (1.0 <= complexity <= 10.0):
            raise ValueError(f"complexity must be 1-10, got {complexity}")
        if not (1.0 <= risk <= 10.0):
            raise ValueError(f"risk must be 1-10, got {risk}")
        if estimated_tokens < 1:
            raise ValueError("estimated_tokens must be >= 1")
        if budget not in {"low", "medium", "high"}:
            budget = "medium"

        context = RoutingContext(
            complexity=complexity,
            risk=risk,
            estimated_tokens=estimated_tokens,
            budget=budget,
            task_type=task_type,
        )
        return await self._engine.route(context)
