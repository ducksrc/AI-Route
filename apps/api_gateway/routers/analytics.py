from fastapi import APIRouter, Depends, Query
from services.analytics.application.use_cases import GetDashboardStatsUseCase
from apps.api_gateway.dependencies import get_dashboard_use_case

router = APIRouter(prefix="/api/v1", tags=["Analytics"])


@router.get("/analytics", summary="Full dashboard stats")
async def get_analytics(
    days: int = Query(default=30, ge=1, le=365, description="Lookback window in days"),
    use_case: GetDashboardStatsUseCase = Depends(get_dashboard_use_case),
) -> dict:
    """Returns aggregated stats: requests, costs, latency, model distribution, escalation rate."""
    return await use_case.execute(days=days)


@router.get("/analytics/models", summary="Model usage distribution")
async def get_model_distribution(
    days: int = Query(default=30, ge=1, le=365),
    use_case: GetDashboardStatsUseCase = Depends(get_dashboard_use_case),
) -> dict:
    from services.analytics.infrastructure.repository import PostgresAnalyticsRepository
    repo = use_case._repo  # type: ignore[attr-defined]
    return await repo.get_model_distribution(days=days)


@router.get("/analytics/costs", summary="Cost breakdown by model")
async def get_cost_summary(
    days: int = Query(default=30, ge=1, le=365),
    use_case: GetDashboardStatsUseCase = Depends(get_dashboard_use_case),
) -> dict:
    repo = use_case._repo  # type: ignore[attr-defined]
    return await repo.get_cost_summary(days=days)
