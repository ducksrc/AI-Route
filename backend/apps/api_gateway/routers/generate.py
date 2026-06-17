import time
import uuid
import json
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from shared.models import GenerateRequest, GenerateResponse
from shared.database import get_db, RequestORM, ResponseORM, RoutingDecisionORM
from shared.exceptions import ProviderUnavailableError
from apps.api_gateway.dependencies import (
    get_analyze_use_case,
    get_route_use_case,
    get_confidence_use_case,
    get_xgb_router,
    get_conversation_store,
    get_model_registry,
)
from apps.api_gateway.session_store import ConversationStore
from services.prompt_analyzer.application.use_cases import AnalyzePromptUseCase
from services.routing_engine.application.use_cases import RouteRequestUseCase
from services.routing_engine.infrastructure.model_registry import InMemoryModelRegistry
from services.confidence_evaluator.application.use_cases import EvaluateAndEscalateUseCase
from router.infer import RouterInference
from model_connectors.connector_factory import get_connector, get_fallback_chain

router = APIRouter(prefix="/api/v1", tags=["Generate"])


def _resolve_provider(registry: InMemoryModelRegistry, model_name: str, fallback: str) -> str:
    """Provider as known to the routing catalog, so the UI stays consistent
    with the /models page even when the connector reports its own SDK name."""
    candidate = registry.get_model(model_name)
    return candidate.provider if candidate else fallback


def _resolve_tier(registry: InMemoryModelRegistry, model_name: str, fallback: str) -> str:
    """Tier of the model that actually served the request. Keeps the decision
    card consistent when a fallback / escalation swaps the model out."""
    candidate = registry.get_model(model_name)
    return candidate.tier.value if candidate else fallback


@router.post("/generate", response_model=GenerateResponse, summary="Full end-to-end generation")
async def generate(
    request: GenerateRequest,
    db: AsyncSession = Depends(get_db),
    analyze_uc: AnalyzePromptUseCase = Depends(get_analyze_use_case),
    route_uc: RouteRequestUseCase = Depends(get_route_use_case),
    confidence_uc: EvaluateAndEscalateUseCase = Depends(get_confidence_use_case),
    xgb_router: RouterInference = Depends(get_xgb_router),
    conversation: ConversationStore = Depends(get_conversation_store),
    registry: InMemoryModelRegistry = Depends(get_model_registry),
) -> GenerateResponse:
    """
    Full pipeline:
    1. Analyze prompt → features
    2. Route → select model
    3. Generate response (with prior-conversation context)
    4. Evaluate confidence → escalate if needed
    5. Persist to DB
    6. Return enriched response
    """
    start_wall = time.monotonic()
    request_id = uuid.uuid4()
    session_id = request.session_id

    # ── Step 1: Analyze ───────────────────────────────────────────────────────
    features = await analyze_uc.execute(request.prompt)
    # Task type is predicted by the local MiniLM + XGBoost classifier.
    task_type = xgb_router.classify(request.prompt)["task_type"]

    # ── Step 2: Route ─────────────────────────────────────────────────────────
    decision = await route_uc.execute(
        complexity=features.complexity,
        risk=features.risk,
        estimated_tokens=features.estimated_tokens,
        budget=request.budget or "medium",
        task_type=task_type,
    )
    selected_model = request.force_model or decision.selected_model

    # ── Step 3: Generate (with conversation context + fallback chain) ─────────
    system_prompt = conversation.build_system_prompt(session_id)
    llm_response = None
    try:
        connector = get_connector(selected_model)
        llm_response = await connector.generate(request.prompt, system_prompt=system_prompt)
    except Exception:
        for fallback in get_fallback_chain(selected_model):
            try:
                llm_response = await fallback.generate(request.prompt, system_prompt=system_prompt)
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

    # ── Record conversation turns so the next request has context ─────────────
    conversation.append(session_id, "user", request.prompt)
    conversation.append(session_id, "assistant", final_response.text)

    # ── Step 6: Return ────────────────────────────────────────────────────────
    return GenerateResponse(
        request_id=request_id,
        session_id=session_id,
        response_text=final_response.text,
        task_type=task_type,
        selected_model=final_response.model,
        provider=_resolve_provider(registry, final_response.model, final_response.provider),
        tier=_resolve_tier(registry, final_response.model, decision.tier.value),
        complexity=features.complexity,
        risk=features.risk,
        confidence=confidence_result.score,
        escalated=was_escalated,
        tokens_used=final_response.total_tokens,
        latency_ms=total_latency_ms,
        cost_usd=final_response.cost_usd,
        routing_reason=decision.reason,
    )


def _sse(event: str, data) -> str:
    """Format a single Server-Sent Event line."""
    return f"data: {json.dumps({'event': event, 'data': data})}\n\n"


@router.post("/generate/stream", summary="Streaming end-to-end generation (SSE)")
async def generate_stream(
    request: GenerateRequest,
    db: AsyncSession = Depends(get_db),
    analyze_uc: AnalyzePromptUseCase = Depends(get_analyze_use_case),
    route_uc: RouteRequestUseCase = Depends(get_route_use_case),
    confidence_uc: EvaluateAndEscalateUseCase = Depends(get_confidence_use_case),
    xgb_router: RouterInference = Depends(get_xgb_router),
    conversation: ConversationStore = Depends(get_conversation_store),
    registry: InMemoryModelRegistry = Depends(get_model_registry),
) -> StreamingResponse:
    """
    Same pipeline as POST /generate, but streamed as Server-Sent Events so the
    frontend can animate each stage. Emits these events in order:

        analyzing → routing → generating → evaluating → complete

    The `data` payload progressively builds up the nested
    {features, decision, response} shape the UI expects. On failure an
    `error` event is emitted before the stream closes.
    """

    async def event_stream():
        start_wall = time.monotonic()
        request_id = uuid.uuid4()
        session_id = request.session_id

        try:
            # ── Step 1: Analyze ───────────────────────────────────────────────
            yield _sse("analyzing", None)
            features = await analyze_uc.execute(request.prompt)
            task_type = xgb_router.classify(request.prompt)["task_type"]
            features_payload = {
                "task_type": task_type,
                "complexity": features.complexity,
                "risk": features.risk,
                "estimated_tokens": features.estimated_tokens,
            }

            # ── Step 2: Route ─────────────────────────────────────────
            yield _sse("routing", {"features": features_payload})
            decision = await route_uc.execute(
                complexity=features.complexity,
                risk=features.risk,
                estimated_tokens=features.estimated_tokens,
                budget=request.budget or "medium",
                task_type=task_type,
            )
            selected_model = request.force_model or decision.selected_model
            decision_payload = {
                "selected_model": decision.selected_model,
                "provider": decision.provider,
                "tier": decision.tier.value,
                "routing_score": decision.routing_score,
                "reason": decision.reason,
            }

            # ── Step 3: Generate (with conversation context + fallback) ───────
            yield _sse("generating", {
                "features": features_payload,
                "decision": decision_payload,
            })

            system_prompt = conversation.build_system_prompt(session_id)
            llm_response = None
            try:
                connector = get_connector(selected_model)
                llm_response = await connector.generate(request.prompt, system_prompt=system_prompt)
            except Exception:
                for fallback in get_fallback_chain(selected_model):
                    try:
                        llm_response = await fallback.generate(request.prompt, system_prompt=system_prompt)
                        selected_model = fallback.model_name
                        break
                    except Exception:
                        continue

            if llm_response is None:
                yield _sse("error", {"message": "All model providers failed"})
                return

            # ── Step 4: Confidence evaluation + escalation ────────────────────
            yield _sse("evaluating", {
                "features": features_payload,
                "decision": decision_payload,
                "response": {
                    "text": llm_response.text,
                    "confidence": None,
                    "escalated": False,
                    "escalated_to": None,
                    "latency_ms": 0,
                    "cost_usd": 0,
                },
            })

            final_response, confidence_result, was_escalated = await confidence_uc.execute(
                prompt=request.prompt,
                initial_response=llm_response,
            )

            total_latency_ms = int((time.monotonic() - start_wall) * 1000)

            # ── Step 5: Persist ───────────────────────────────────────────────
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
            db.add(ResponseORM(
                request_id=request_id,
                response_text=final_response.text,
                escalated=was_escalated,
            ))
            db.add(RoutingDecisionORM(
                request_id=request_id,
                selected_model=final_response.model,
                alternative_models=decision.alternatives,
                routing_reason=decision.reason,
                routing_score=decision.routing_score,
            ))
            await db.flush()
            await db.commit()

            # ── Record conversation turns for next-request context ────────────
            conversation.append(session_id, "user", request.prompt)
            conversation.append(session_id, "assistant", final_response.text)

            # ── Step 6: Complete ──────────────────────────────────────────────
            yield _sse("complete", {
                "request_id": str(request_id),
                "session_id": session_id,
                "features": features_payload,
                "decision": {
                    **decision_payload,
                    "selected_model": final_response.model,
                    "provider": _resolve_provider(
                        registry, final_response.model, final_response.provider
                    ),
                    "tier": _resolve_tier(
                        registry, final_response.model, decision.tier.value
                    ),
                },
                "response": {
                    "text": final_response.text,
                    "confidence": confidence_result.score,
                    "escalated": was_escalated,
                    "escalated_to": final_response.model if was_escalated else None,
                    "latency_ms": total_latency_ms,
                    "cost_usd": final_response.cost_usd,
                },
            })

        except Exception as exc:  # noqa: BLE001 — surface any failure to the client
            await db.rollback()
            yield _sse("error", {"message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )