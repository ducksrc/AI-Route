from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any


class EscalationAction(str, Enum):
    RETURN = "return"           # confidence > 85 → return to user
    RETRY = "retry"             # 70-85 → retry same model
    ESCALATE = "escalate"       # 50-70 → escalate to larger model
    HUMAN_REVIEW = "human_review"  # < 50 → flag for human


@dataclass(frozen=True)
class ConfidenceResult:
    score: float                # 0-100
    action: EscalationAction
    signals: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_score(cls, score: float, signals: dict) -> "ConfidenceResult":
        score = max(0.0, min(100.0, score))
        if score > 85:
            action = EscalationAction.RETURN
        elif score > 70:
            action = EscalationAction.RETRY
        elif score > 50:
            action = EscalationAction.ESCALATE
        else:
            action = EscalationAction.HUMAN_REVIEW
        return cls(score=round(score, 1), action=action, signals=signals)
