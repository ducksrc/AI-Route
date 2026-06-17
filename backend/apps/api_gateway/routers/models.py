from fastapi import APIRouter, Depends

from apps.api_gateway.dependencies import get_model_registry
from services.routing_engine.infrastructure.model_registry import InMemoryModelRegistry

router = APIRouter(prefix="/api/v1", tags=["Models"])


@router.get(
    "/models",
    summary="List the catalog of routable models",
    response_description="All model candidates the routing engine can select from.",
)
async def list_models(
    registry: InMemoryModelRegistry = Depends(get_model_registry),
) -> dict:
    """
    Returns the live model catalog used by the routing engine, including each
    model's provider, tier, cost, latency, success rate, context window and the
    task types it is suited for. The frontend Models page renders this directly.
    """
    models = [
        {
            "name": m.name,
            "provider": m.provider,
            "tier": m.tier.value,
            "cost_per_1k_tokens": m.cost_per_1k_tokens,
            "avg_latency_ms": m.avg_latency_ms,
            "success_rate": m.historical_success_rate,
            "max_context_tokens": m.max_context_tokens,
            "task_types": m.task_types,
        }
        for m in registry.get_active_models()
    ]
    return {"models": models, "count": len(models)}
