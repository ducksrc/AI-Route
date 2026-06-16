from dataclasses import dataclass


@dataclass(frozen=True)
class ComplexityScore:
    score: float       # 1.0 – 10.0
    label: str         # simple / moderate / complex / expert
    signals: dict      # contributing factors

    @classmethod
    def from_raw(cls, score: float, signals: dict) -> "ComplexityScore":
        score = max(1.0, min(10.0, score))
        if score <= 3:
            label = "simple"
        elif score <= 6:
            label = "moderate"
        elif score <= 8:
            label = "complex"
        else:
            label = "expert"
        return cls(score=round(score, 2), label=label, signals=signals)
