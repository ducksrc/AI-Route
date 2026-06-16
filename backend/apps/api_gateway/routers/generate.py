import time
import uuid
import json
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from shared.models import GenerateRequest, GenerateResponse
from shared.database import get_optional_db, RequestORM, ResponseORM, RoutingDecisionORM
from shared.exceptions import ProviderUnavailableError
from shared.session_store import session_store, Turn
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
    db: AsyncSession = Depends(get_optional_db),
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

    # ── Session history ───────────────────────────────────────────────────────
    sid = request.session_id or session_store.new_session_id()
    session = session_store.get_or_create(sid)
    session.add_turn(Turn(
        prompt=request.prompt,
        response_text=final_response.text,
        task_type=features.task_type,
        selected_model=final_response.model,
        tier=decision.tier.value,
        complexity=features.complexity,
        risk=features.risk,
        confidence=confidence_result.score,
        latency_ms=total_latency_ms,
        cost_usd=final_response.cost_usd,
    ))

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
    try:
        if db is not None:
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
    except Exception:
        pass  # DB unavailable — skip persistence, continue returning response

    # ── Step 6: Return ────────────────────────────────────────────────────────
    return GenerateResponse(
        request_id=request_id,
        session_id=sid,
        response_text=final_response.text,
        task_type=features.task_type,
        selected_model=final_response.model,
        provider=final_response.provider,
        tier=decision.tier.value,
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
    db: AsyncSession = Depends(get_optional_db),
    analyze_uc: AnalyzePromptUseCase = Depends(get_analyze_use_case),
    route_uc: RouteRequestUseCase = Depends(get_route_use_case),
    confidence_uc: EvaluateAndEscalateUseCase = Depends(get_confidence_use_case),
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

        try:
            # ── Session + Topic context ───────────────────────────────────────
            sid = request.session_id or session_store.new_session_id()
            session = session_store.get_or_create(sid)

            # ── Step 1: Analyze ───────────────────────────────────────────────
            yield _sse("analyzing", None)
            features = await analyze_uc.execute(request.prompt)
            features_payload = {
                "task_type": features.task_type,
                "complexity": features.complexity,
                "risk": features.risk,
                "estimated_tokens": features.estimated_tokens,
            }

            # ── Topic detection (uses session's TopicManager) ─────────────────
            topic_id = None
            try:
                from apps.api_gateway.dependencies import _xgb_router
                enc = _xgb_router._encoder
                emb = enc.encode(request.prompt)
                topic = session.topic_manager.assign(emb, request.prompt)
                topic_id = topic.id
                # Also update the rolling session embedding
                session.session_manager.update(emb)
            except Exception:
                pass  # Topic detection is best-effort

            # ── Step 2: Route ─────────────────────────────────────────────────
            yield _sse("routing", {"features": features_payload})
            decision = await route_uc.execute(
                complexity=features.complexity,
                risk=features.risk,
                estimated_tokens=features.estimated_tokens,
                budget=request.budget or "medium",
            )
            selected_model = request.force_model or decision.selected_model
            decision_payload = {
                "selected_model": decision.selected_model,
                "provider": decision.provider,
                "tier": decision.tier.value,
                "routing_score": decision.routing_score,
                "reason": decision.reason,
            }

            # ── Step 3: Generate (with fallback chain) ────────────────────────
            yield _sse("generating", {
                "features": features_payload,
                "decision": decision_payload,
            })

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

            # ── Session history ───────────────────────────────────────────────
            sid = request.session_id or session_store.new_session_id()
            session = session_store.get_or_create(sid)
            session.add_turn(Turn(
                prompt=request.prompt,
                response_text=final_response.text,
                task_type=features.task_type,
                selected_model=final_response.model,
                tier=decision.tier.value,
                complexity=features.complexity,
                risk=features.risk,
                confidence=confidence_result.score,
                latency_ms=total_latency_ms,
                cost_usd=final_response.cost_usd,
                topic_id=topic_id,
            ))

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
            try:
                if db is not None:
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
            except Exception:
                pass  # DB unavailable — skip persistence, continue streaming

            # ── Step 6: Complete ──────────────────────────────────────────────
            yield _sse("complete", {
                "request_id": str(request_id),
                "session_id": sid,
                "topic_id": topic_id,
                "features": features_payload,
                "decision": {
                    **decision_payload,
                    "selected_model": final_response.model,
                    "provider": final_response.provider,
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
            if db is not None:
                try:
                    await db.rollback()
                except Exception:
                    pass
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