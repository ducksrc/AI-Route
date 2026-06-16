from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum
from uuid import UUID, uuid4
from datetime import datetime


class ModelTier(str, Enum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class ModelProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    OLLAMA = "ollama"
    MISTRAL = "mistral"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class EscalationAction(str, Enum):
    RETURN = "return"
    RETRY = "retry"
    ESCALATE = "escalate"
    HUMAN_REVIEW = "human_review"


# ── Request / Response DTOs ─────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=32000)
    user_id: Optional[str] = None


class AnalyzeResponse(BaseModel):
    """
    Exact output contract of the Prompt Analyzer.
    task_type, complexity, and risk are determined by Claude.
    estimated_tokens is an exact count via tiktoken cl100k_base.
    """
    task_type: str
    complexity: float = Field(..., ge=1, le=10)
    risk: float = Field(..., ge=1, le=10)
    estimated_tokens: int


class RouteRequest(BaseModel):
    complexity: float = Field(..., ge=1, le=10, description="Complexity score from Prompt Analyzer (1-10)")
    risk: float = Field(..., ge=1, le=10, description="Risk score from Prompt Analyzer (1-10)")
    estimated_tokens: int = Field(..., ge=1, description="Token count from Prompt Analyzer")
    budget: Optional[str] = Field(default="medium", description="low | medium | high")


class ScoreBreakdown(BaseModel):
    """Shows how each factor contributes to the final routing score."""
    complexity_raw: float = Field(..., description="Raw complexity input (1-10)")
    risk_raw: float = Field(..., description="Raw risk input (1-10)")
    context_score: float = Field(..., description="Tokens normalised to 1-10")
    complexity_component: float = Field(..., description="0.4 × complexity")
    risk_component: float = Field(..., description="0.4 × risk")
    context_component: float = Field(..., description="0.2 × context_score")
    final_score: float = Field(..., description="Sum of three components (0-10)")
    tier: ModelTier = Field(..., description="Tier derived from score band")


class RouteResponse(BaseModel):
    selected_model: str
    provider: ModelProvider
    tier: ModelTier
    score_breakdown: ScoreBreakdown
    reason: str
    alternatives: List[Dict[str, Any]] = []


class GenerateRequest(BaseModel):
    prompt: str
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    budget: Optional[str] = "medium"
    force_model: Optional[str] = None


class GenerateResponse(BaseModel):
    request_id: UUID = Field(default_factory=uuid4)
    session_id: Optional[str] = None
    response_text: str
    task_type: str
    selected_model: str
    provider: str
    tier: str
    complexity: float
    risk: float
    confidence: float
    escalated: bool
    tokens_used: int
    latency_ms: int
    cost_usd: float
    routing_reason: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class FeedbackRequest(BaseModel):
    request_id: UUID
    rating: int = Field(..., ge=1, le=5)
    comments: Optional[str] = None


class FeedbackResponse(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    request_id: UUID
    rating: int
    message: str = "Feedback recorded"


class ModelResponse(BaseModel):
    text: str
    model: str
    provider: str
    tokens_used: int
    latency_ms: int
    cost_usd: float
    raw_logprobs: Optional[List[float]] = None


class ConfidenceResult(BaseModel):
    score: float = Field(..., ge=0, le=100)
    action: EscalationAction
    signals: Dict[str, Any] = {}


class AnalyticsEvent(BaseModel):
    event_type: str
    request_id: str
    user_id: Optional[str] = None
    payload: Dict[str, Any] = {}
    timestamp: datetime = Field(default_factory=datetime.utcnow)
