from services.analytics.domain.entities import AnalyticsEvent, RequestStats
from services.analytics.domain.interfaces import IAnalyticsRepository


class RecordEventUseCase:
    def __init__(self, repo: IAnalyticsRepository):
        self._repo = repo

    async def execute(self, event: AnalyticsEvent) -> None:
        await self._repo.record_event(event)


class GetDashboardStatsUseCase:
    def __init__(self, repo: IAnalyticsRepository):
        self._repo = repo

    async def execute(self, days: int = 30) -> dict:
        stats = await self._repo.get_stats(days)
        model_dist = await self._repo.get_model_distribution(days)
        cost_summary = await self._repo.get_cost_summary(days)

        return {
            "period_days": days,
            "overview": {
                "total_requests": stats.total_requests,
                "avg_complexity": round(stats.avg_complexity, 2),
                "avg_risk": round(stats.avg_risk, 2),
                "avg_confidence": round(stats.avg_confidence, 2),
                "avg_latency_ms": round(stats.avg_latency_ms, 1),
                "total_cost_usd": round(stats.total_cost_usd, 4),
                "escalation_rate_pct": round(stats.escalation_rate * 100, 1),
            },
            "model_distribution": model_dist,
            "cost_summary": cost_summary,
        }
