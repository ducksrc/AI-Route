from datetime import datetime, timedelta
from typing import Any
import logging
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, Integer

from services.analytics.domain.entities import AnalyticsEvent, RequestStats
from services.analytics.domain.interfaces import IAnalyticsRepository
from shared.database import RequestORM, RoutingDecisionORM, FeedbackORM


class PostgresAnalyticsRepository(IAnalyticsRepository):
    """
    Reads analytics from the requests and routing_decisions tables.
    Events are written directly to the DB via the request lifecycle —
    no separate event store is required for the hackathon scope.
    """

    _logger = logging.getLogger(__name__)

    def __init__(self, db: AsyncSession):
        self._db = db

    async def record_event(self, event: AnalyticsEvent) -> None:
        # In production: write to Kafka / event store.
        # Events are already captured in the requests table via the generate endpoint.
        self._logger.debug("analytics event: type=%s request_id=%s", event.event_type, event.request_id)

    async def get_stats(self, days: int = 30) -> RequestStats:
        since = datetime.utcnow() - timedelta(days=days)

        result = await self._db.execute(
            select(
                func.count(RequestORM.id).label("total"),
                func.avg(RequestORM.complexity_score).label("avg_complexity"),
                func.avg(RequestORM.risk_score).label("avg_risk"),
                func.avg(RequestORM.confidence).label("avg_confidence"),
                func.avg(RequestORM.latency_ms).label("avg_latency"),
                func.sum(RequestORM.cost).label("total_cost"),
                func.avg(RequestORM.escalated.cast(Integer)).label("escalation_rate"),
            ).where(RequestORM.created_at >= since)
        )
        row = result.one()

        model_dist = await self.get_model_distribution(days)

        return RequestStats(
            total_requests=row.total or 0,
            avg_complexity=float(row.avg_complexity or 0),
            avg_risk=float(row.avg_risk or 0),
            avg_confidence=float(row.avg_confidence or 0),
            avg_latency_ms=float(row.avg_latency or 0),
            total_cost_usd=float(row.total_cost or 0),
            escalation_rate=float(row.escalation_rate or 0),
            model_distribution=model_dist,
        )

    async def get_model_distribution(self, days: int = 30) -> dict:
        since = datetime.utcnow() - timedelta(days=days)
        result = await self._db.execute(
            select(
                RequestORM.selected_model,
                func.count(RequestORM.id).label("count"),
            )
            .where(RequestORM.created_at >= since)
            .group_by(RequestORM.selected_model)
            .order_by(func.count(RequestORM.id).desc())
        )
        rows = result.all()
        total = sum(r.count for r in rows) or 1
        return {
            r.selected_model: {
                "count": r.count,
                "percentage": round(r.count / total * 100, 1),
            }
            for r in rows
            if r.selected_model
        }

    async def get_cost_summary(self, days: int = 30) -> dict:
        since = datetime.utcnow() - timedelta(days=days)
        result = await self._db.execute(
            select(
                RequestORM.selected_model,
                func.sum(RequestORM.cost).label("total_cost"),
                func.count(RequestORM.id).label("count"),
            )
            .where(RequestORM.created_at >= since)
            .group_by(RequestORM.selected_model)
            .order_by(func.sum(RequestORM.cost).desc())
        )
        rows = result.all()
        return {
            r.selected_model: {
                "total_cost_usd": round(float(r.total_cost or 0), 4),
                "request_count": r.count,
                "avg_cost_usd": round(float(r.total_cost or 0) / max(1, r.count), 6),
            }
            for r in rows
            if r.selected_model
        }

    async def get_requests_over_time(self, days: int = 30) -> list[dict]:
        """Daily request counts and total cost, ordered chronologically."""
        since = datetime.utcnow() - timedelta(days=days)
        day_col = func.date(RequestORM.created_at).label("day")
        result = await self._db.execute(
            select(
                day_col,
                func.count(RequestORM.id).label("requests"),
                func.sum(RequestORM.cost).label("cost"),
            )
            .where(RequestORM.created_at >= since)
            .group_by(day_col)
            .order_by(day_col)
        )
        rows = result.all()
        return [
            {
                "day": str(r.day),
                "requests": r.requests,
                "cost": round(float(r.cost or 0), 4),
            }
            for r in rows
        ]
