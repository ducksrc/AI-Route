from fastapi import APIRouter, HTTPException
from typing import List, Optional
from pydantic import BaseModel
from shared.session_store import session_store

router = APIRouter(prefix="/api/v1", tags=["Session"])


class TurnOut(BaseModel):
    prompt: str
    response_text: str
    task_type: str
    selected_model: str
    tier: str
    complexity: float
    risk: float
    confidence: float
    latency_ms: int
    cost_usd: float
    topic_id: Optional[int]
    timestamp: str


class HistoryResponse(BaseModel):
    session_id: str
    turns: List[TurnOut]


@router.get("/sessions/{session_id}/history", response_model=HistoryResponse)
async def get_history(session_id: str):
    """Return all turns for a session."""
    session = session_store.get(session_id)
    if not session:
        return HistoryResponse(session_id=session_id, turns=[])
    turns = [TurnOut(**t.__dict__) for t in session.turns]
    return HistoryResponse(session_id=session_id, turns=turns)


@router.delete("/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear a session's history."""
    session_store.delete(session_id)
    return {"message": "Session cleared"}
