import time
import uuid
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from shared.models import GenerateRequest, GenerateResponse
from shared.database import get_db, RequestORM, ResponseORM, RoutingDecisionORM
from shared.exceptions import ProviderUnavailableError
from apps.api_gateway.dependencies import (
    get_analyze_use_case,
    get_route_use_case,
    get_confidence_use_case,
)
from services.prompt_analyzer.application.use_cases import AnalyzePromptUseCase
from services.routing_engine.application.use_cases import RouteRequestUseCase
from services.confidence_evaluator.application.use_cases import EvaluateAndEscalateUseCase
from model_connectors.connector_factory import get_connector, get_fallback_chain

router = APIRouter(prefix="/api/v1", tags=["Generate"])


@router.post("/generate", response_model=GenerateResponse, summary="Full end-to-end generation")
async def generate(
    request: GenerateRequest,
    db: AsyncSession = Depends(get_db),
    analyze_uc: AnalyzePromptUseCase = Depends(get_analyze_use_case),
    route_uc: RouteRequestUseCase = Depends(get_route_use_case),
    confidence_uc: EvaluateAndEscalateUseCase = Depends(get_confidence_use_case),
) -> GenerateResponse:
    """
    Full pipeline:
    1. Analyze prompt → features
    2. Route → select model
    3. Generate response
    4. Evaluate confidence → escalate if needed
    5. Persist to DB
    6. Return enriched response
    """
    start_wall = time.monotonic()
    request_id = uuid.uuid4()

    # ── Step 1: Analyze ───────────────────────────────────────────────────────
    features = await analyze_uc.execute(request.prompt)

    # ── Step 2: Route ─────────────────────────────────────────────────────────
    decision = await route_uc.execute(
        complexity=features.complexity,
        risk=features.risk,
        estimated_tokens=features.estimated_tokens,
        budget=request.budget or "medium",
    )
    selected_model = request.force_model or decision.selected_model

    # ── Step 3: Generate (with fallback chain) ────────────────────────────────
    llm_response = None
    connector = get_connector(selected_model)
    try:
        llm_response = await connector.generate(request.prompt)
    except (ProviderUnavailableError, Exception):
        for fallback in get_fallback_chain(selected_model):
            try:
                llm_response = await fallback.generate(request.prompt)
                selected_model = fallback.model_name
                break
            except Exception:
                continue

    if llm_response is None:
        raise HTTPException(status_code=503, detail="All model providers failed")

    # ── Step 4: Confidence evaluation + escalation ────────────────────────────
    final_response, confidence_result, was_escalated = await confidence_uc.execute(
        prompt=request.prompt,
        initial_response=llm_response,
    )

    total_latency_ms = int((time.monotonic() - start_wall) * 1000)

    # ── Step 5: Persist ───────────────────────────────────────────────────────
    req_orm = RequestORM(
        id=request_id,
        user_id=uuid.UUID(request.user_id) if request.user_id else None,
        prompt=request.prompt,
        complexity_score=features.complexity,
        risk_score=features.risk,
        selected_model=final_response.model,
        tokens=final_response.total_tokens,
        cost=final_response.cost_usd,
        latency_ms=total_latency_ms,
        confidence=confidence_result.score,
        escalated=was_escalated,
        created_at=datetime.utcnow(),
    )
    db.add(req_orm)

    resp_orm = ResponseORM(
        request_id=request_id,
        response_text=final_response.text,
        escalated=was_escalated,
    )
    db.add(resp_orm)

    routing_orm = RoutingDecisionORM(
        request_id=request_id,
        selected_model=final_response.model,
        alternative_models=decision.alternatives,
        routing_reason=decision.reason,
        routing_score=decision.routing_score,
    )
    db.add(routing_orm)
    await db.flush()
    await db.commit()

    # ── Step 6: Return ────────────────────────────────────────────────────────
    return GenerateResponse(
        request_id=request_id,
        response_text=final_response.text,
        selected_model=final_response.model,
        provider=final_response.provider,
        complexity=features.complexity,
        risk=features.risk,
        confidence=confidence_result.score,
        escalated=was_escalated,
        tokens_used=final_response.total_tokens,
        latency_ms=total_latency_ms,
        cost_usd=final_response.cost_usd,
        routing_reason=decision.reason,
    )
