from fastapi import Depends
from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession

from shared.database import get_db
from shared.storage import FallbackAnalyticsRepository

# ── Prompt Analyzer ──────────────────────────────────────────────────────────
# Use XGBoost router (local, free) instead of LLMPromptAnalyzer (requires Claude API)
from router.infer import RouterInference as _RouterInference
from services.prompt_analyzer.infrastructure.llm_analyzer import HeuristicPromptAnalyzer
from services.prompt_analyzer.application.use_cases import AnalyzePromptUseCase

# ── Complexity Scorer ────────────────────────────────────────────────────────
from services.complexity_scorer.infrastructure.scorer import HeuristicComplexityScorer
from services.complexity_scorer.application.use_cases import ScoreComplexityUseCase

# ── Risk Scorer ──────────────────────────────────────────────────────────────
from services.risk_scorer.infrastructure.scorer import KeywordRiskScorer
from services.risk_scorer.application.use_cases import ScoreRiskUseCase

# ── Routing Engine ────────────────────────────────────────────────────────────
from services.routing_engine.infrastructure.model_registry import InMemoryModelRegistry
from services.routing_engine.infrastructure.router import AdaptiveRoutingEngine, BudgetAwareModelSelector
from services.routing_engine.application.use_cases import RouteRequestUseCase

# ── Confidence Evaluator ──────────────────────────────────────────────────────
from services.confidence_evaluator.infrastructure.evaluator import HeuristicConfidenceEvaluator
from services.confidence_evaluator.application.use_cases import EvaluateAndEscalateUseCase

# ── Analytics ─────────────────────────────────────────────────────────────────
from services.analytics.infrastructure.repository import PostgresAnalyticsRepository
from services.analytics.application.use_cases import RecordEventUseCase, GetDashboardStatsUseCase

# ── Conversation memory ───────────────────────────────────────────────────────
from apps.api_gateway.session_store import ConversationStore


# Singletons (constructed once per process)
_xgb_router = _RouterInference()          # XGBoost router — local, no API key needed
_analyzer = HeuristicPromptAnalyzer()     # fallback heuristic analyzer for legacy endpoints
_complexity_scorer = HeuristicComplexityScorer()
_risk_scorer = KeywordRiskScorer()
_model_registry = InMemoryModelRegistry()
_routing_engine = AdaptiveRoutingEngine(_model_registry, BudgetAwareModelSelector())
_confidence_evaluator = HeuristicConfidenceEvaluator()
_conversation_store = ConversationStore()   # in-memory per-session transcripts


def get_analyze_use_case() -> AnalyzePromptUseCase:
    return AnalyzePromptUseCase(_analyzer)


def get_complexity_use_case() -> ScoreComplexityUseCase:
    return ScoreComplexityUseCase(_complexity_scorer)


def get_risk_use_case() -> ScoreRiskUseCase:
    return ScoreRiskUseCase(_risk_scorer)


def get_route_use_case() -> RouteRequestUseCase:
    return RouteRequestUseCase(_routing_engine)


def get_model_registry() -> InMemoryModelRegistry:
    """Returns the singleton model registry (catalog of routable models)."""
    return _model_registry


def get_xgb_router() -> _RouterInference:
    """Returns the singleton XGBoost router for direct routing decisions."""
    return _xgb_router


def get_conversation_store() -> ConversationStore:
    """Returns the singleton in-memory conversation store."""
    return _conversation_store


def get_confidence_use_case() -> EvaluateAndEscalateUseCase:
    return EvaluateAndEscalateUseCase(_confidence_evaluator, _model_registry)


async def get_record_event_use_case(db: Optional[AsyncSession] = Depends(get_db)) -> RecordEventUseCase:
    repo = PostgresAnalyticsRepository(db) if db is not None else FallbackAnalyticsRepository()
    return RecordEventUseCase(repo)


async def get_dashboard_use_case(db: Optional[AsyncSession] = Depends(get_db)) -> GetDashboardStatsUseCase:
    repo = PostgresAnalyticsRepository(db) if db is not None else FallbackAnalyticsRepository()
    return GetDashboardStatsUseCase(repo)
