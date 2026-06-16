from dataclasses import dataclass
from typing import Literal

TASK_TYPES = Literal[
    "question_answering",
    "code_generation",
    "summarization",
    "translation",
    "system_design",
    "data_analysis",
    "creative_writing",
    "math_reasoning",
    "classification",
    "other",
]


@dataclass
class PromptAnalysis:
    """
    Structured output of the Prompt Analyzer.
    All four fields are determined by the LLM (with tiktoken for token count).
    """
    task_type: str           # one of TASK_TYPES
    complexity: float        # 1.0 – 10.0
    risk: float              # 1.0 – 10.0
    estimated_tokens: int    # tiktoken cl100k_base count

    def __post_init__(self):
        self.complexity = round(max(1.0, min(10.0, float(self.complexity))), 1)
        self.risk = round(max(1.0, min(10.0, float(self.risk))), 1)
        self.estimated_tokens = max(1, int(self.estimated_tokens))

    def to_dict(self) -> dict:
        return {
            "task_type": self.task_type,
            "complexity": self.complexity,
            "risk": self.risk,
            "estimated_tokens": self.estimated_tokens,
        }
