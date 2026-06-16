from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Optional
from uuid import UUID, uuid4


@dataclass
class AnalyticsEvent:
    event_type: str
    request_id: str
    payload: Dict[str, Any] = field(default_factory=dict)
    user_id: Optional[str] = None
    id: UUID = field(default_factory=uuid4)
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class RequestStats:
    total_requests: int
    avg_complexity: float
    avg_risk: float
    avg_confidence: float
    avg_latency_ms: float
    total_cost_usd: float
    escalation_rate: float
    model_distribution: Dict[str, int]
