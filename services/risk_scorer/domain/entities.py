from dataclasses import dataclass
from enum import Enum


class RiskCategory(str, Enum):
    LOW = "low"          # 1-3: summarization, translation, grammar
    MEDIUM = "medium"    # 4-6: code gen, business advice
    HIGH = "high"        # 7-10: medical, legal, finance, security


@dataclass(frozen=True)
class RiskScore:
    score: float           # 1.0 – 10.0
    category: RiskCategory
    triggered_domains: list
    signals: dict

    @classmethod
    def from_raw(cls, score: float, triggered: list, signals: dict) -> "RiskScore":
        score = max(1.0, min(10.0, score))
        if score >= 7:
            cat = RiskCategory.HIGH
        elif score >= 4:
            cat = RiskCategory.MEDIUM
        else:
            cat = RiskCategory.LOW
        return cls(
            score=round(score, 2),
            category=cat,
            triggered_domains=triggered,
            signals=signals,
        )
