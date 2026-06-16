from fastapi import APIRouter, Depends, HTTPException
from shared.models import RouteRequest, RouteResponse, ScoreBreakdown, ModelProvider, ModelTier
from services.routing_engine.domain.entities import MAX_CONTEXT_TOKENS_FOR_SCORE
from services.routing_engine.application.use_cases import RouteRequestUseCase
from apps.api_gateway.dependencies import get_route_use_case

router = APIRouter(prefix="/api/v1", tags=["Routing"])


@router.post(
    "/route",
    response_model=RouteResponse,
    summary="Select the optimal model tier and model",
    response_description=(
        "Applies score = 0.4×complexity + 0.4×risk + 0.2×context_score "
        "then maps the result to SMALL / MEDIUM / LARGE."
    ),
)
async def route_request(
    request: RouteRequest,
    use_case: RouteRequestUseCase = Depends(get_route_use_case),
) -> RouteResponse:
    """
    **Adaptive Routing Engine**

    Routing formula:

        score = 0.4 × complexity + 0.4 × risk + 0.2 × context_score

    Where `context_score = min(10, estimated_tokens / 20 000 × 10)`.

    | Score band | Tier   | Default models                        |
    |-----------|--------|---------------------------------------|
    | 0 – 3     | SMALL  | llama3, mistral (free, local)         |
    | 3 – 6     | MEDIUM | gemini-1.5-flash, gpt-3.5-turbo       |
    | 6 – 10    | LARGE  | claude-sonnet-4-6, gpt-4o, gemini-pro |
    """
    try:
        decision = await use_case.execute(
            complexity=request.complexity,
            risk=request.risk,
            estimated_tokens=request.estimated_tokens,
            budget=request.budget or "medium",
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    # Reconstruct context_score for the breakdown (same formula used inside the engine)
    raw_context = request.estimated_tokens / MAX_CONTEXT_TOKENS_FOR_SCORE * 10.0
    context_score = round(max(1.0, min(10.0, raw_context)), 2)

    breakdown = ScoreBreakdown(
        complexity_raw=request.complexity,
        risk_raw=request.risk,
        context_score=context_score,
        complexity_component=decision.complexity_component,
        risk_component=decision.risk_component,
        context_component=decision.context_component,
        final_score=decision.routing_score,
        tier=ModelTier(decision.tier.value),
    )

    return RouteResponse(
        selected_model=decision.selected_model,
        provider=ModelProvider(decision.provider),
        tier=ModelTier(decision.tier.value),
        score_breakdown=breakdown,
        reason=decision.reason,
        alternatives=decision.alternatives,
    )
