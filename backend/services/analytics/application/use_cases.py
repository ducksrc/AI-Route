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

    # Tier inferred from model name → keeps the UI colour/grouping consistent.
    @staticmethod
    def _infer_tier(model: str) -> str:
        name = (model or "").lower()
        if any(k in name for k in ("llama", "mistral", "mini", "flash", "3.5", "3-5", "haiku")):
            if any(k in name for k in ("mini", "flash", "3.5", "3-5")):
                return "medium"
            return "small"
        if any(k in name for k in ("gpt-4o", "claude", "pro", "opus", "sonnet", "large")):
            return "large"
        return "medium"

    # Per-1k cost of the largest tier — used to estimate the "no-gateway" baseline.
    _LARGE_TIER_COST_PER_1K = 0.005

    async def execute(self, days: int = 30) -> dict:
        stats = await self._repo.get_stats(days)
        model_dist = await self._repo.get_model_distribution(days)
        cost_summary = await self._repo.get_cost_summary(days)
        requests_over_time = await self._repo.get_requests_over_time(days)

        # ── Reshape model_distribution dict → array the frontend expects ──────
        model_distribution = [
            {
                "name": name,
                "count": info["count"],
                "pct": info["percentage"],
                "tier": self._infer_tier(name),
            }
            for name, info in model_dist.items()
        ]

        # ── Reshape cost_summary dict → cost_by_model array ───────────────────
        cost_by_model = [
            {"name": name, "cost": info["total_cost_usd"]}
            for name, info in cost_summary.items()
        ]

        # ── Estimate savings vs. always using a large-tier model ──────────────
        actual_cost = round(stats.total_cost_usd, 4)
        avg_tokens = (
            stats.total_tokens / stats.total_requests
            if getattr(stats, "total_tokens", 0) and stats.total_requests
            else 2000
        )
        cost_without_gateway = round(
            stats.total_requests * avg_tokens / 1000 * self._LARGE_TIER_COST_PER_1K,
            4,
        )
        savings_pct = (
            round((cost_without_gateway - actual_cost) / cost_without_gateway * 100, 1)
            if cost_without_gateway > 0
            else 0.0
        )

        return {
            "period_days": days,
            "overview": {
                "total_requests": stats.total_requests,
                "avg_complexity": round(stats.avg_complexity, 2),
                "avg_risk": round(stats.avg_risk, 2),
                "avg_confidence": round(stats.avg_confidence, 2),
                "avg_latency_ms": round(stats.avg_latency_ms, 1),
                "total_cost_usd": actual_cost,
                "escalation_rate_pct": round(stats.escalation_rate * 100, 1),
            },
            "cost_without_gateway_usd": cost_without_gateway,
            "savings_pct": savings_pct,
            "model_distribution": model_distribution,
            "requests_over_time": requests_over_time,
            "cost_by_model": cost_by_model,
        }
