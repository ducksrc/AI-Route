import uuid
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from shared.models import FeedbackRequest, FeedbackResponse
from shared.database import get_db, FeedbackORM, RequestORM

router = APIRouter(prefix="/api/v1", tags=["Feedback"])


@router.post("/feedback", response_model=FeedbackResponse, summary="Submit response feedback")
async def submit_feedback(
    request: FeedbackRequest,
    db: AsyncSession = Depends(get_db),
) -> FeedbackResponse:
    """
    Records user feedback (1-5 stars + optional comments) for a given request.
    This data is used to improve future routing decisions.
    """
    # Verify request exists
    result = await db.execute(
        select(RequestORM).where(RequestORM.id == request.request_id)
    )
    req = result.scalar_one_or_none()
    if not req:
        raise HTTPException(status_code=404, detail=f"Request {request.request_id} not found")

    feedback_id = uuid.uuid4()
    fb = FeedbackORM(
        id=feedback_id,
        request_id=request.request_id,
        rating=request.rating,
        comments=request.comments,
    )
    db.add(fb)
    await db.flush()
    await db.commit()

    return FeedbackResponse(
        id=feedback_id,
        request_id=request.request_id,
        rating=request.rating,
    )
