"""
Feature Fusion Layer  (Phase 4)
================================
Builds the 772-dimensional feature vector fed to XGBoost.

Vector layout:
    [ query_embedding   (384)   — current prompt
    | context_embedding (384)   — mean of last 5 user queries
    | prompt_length     (1)     — character count
    | code_score        (1)     — code keyword density [0,1]
    | math_score        (1)     — math keyword density [0,1]
    | retrieval_score   (1)     — needs up-to-date info? 0 or 1 ]
    = 772 dimensions total

All scalar features are kept raw (not normalized) because XGBoost
handles mixed scales natively via tree splits.
"""

import re
import numpy as np

# ── Code signal keywords ───────────────────────────────────────────────────────
_CODE_PATTERNS = re.compile(
    r"\b(def |class |import |from .+ import|SELECT |INSERT |UPDATE |DELETE "
    r"|function |const |let |var |=>|docker|kubectl|git |pip |npm |curl |bash"
    r"|\.py|\.js|\.ts|\.sql|\.sh|\.json|\.yaml|\.yml"
    r"|async |await |return |if __name__|try:|except:|raise )\b",
    re.IGNORECASE,
)

# ── Math signal keywords ───────────────────────────────────────────────────────
_MATH_PATTERNS = re.compile(
    r"\b(integral|derivative|proof|theorem|equation|matrix|eigenvalue"
    r"|gradient|divergence|laplacian|probability|bayes|hypothesis"
    r"|regression|calculus|algebra|geometry|statistics|variance"
    r"|covariance|stochastic|differential|polynomial|logarithm"
    r"|trigonometry|fourier|convolution|determinant)\b",
    re.IGNORECASE,
)

# ── Retrieval-need keywords ───────────────────────────────────────────────────
_RETRIEVAL_PATTERNS = re.compile(
    r"\b(latest|today|current|2025|2026|news|recent|now|last week"
    r"|this year|live|real-time|stock price|weather|score)\b",
    re.IGNORECASE,
)


def _code_score(text: str) -> float:
    """Proportion of code-signal hits relative to word count (clamped 0-1)."""
    hits = len(_CODE_PATTERNS.findall(text))
    words = max(1, len(text.split()))
    return min(1.0, hits / (words * 0.15))


def _math_score(text: str) -> float:
    """Proportion of math-signal hits relative to word count (clamped 0-1)."""
    hits = len(_MATH_PATTERNS.findall(text))
    words = max(1, len(text.split()))
    return min(1.0, hits / (words * 0.10))


def _retrieval_score(text: str) -> float:
    """Whether the prompt likely needs up-to-date information (0 or 1)."""
    return 1.0 if _RETRIEVAL_PATTERNS.search(text) else 0.0


def build_features(
    query_embedding: np.ndarray,
    context_embedding: np.ndarray,
    prompt: str,
) -> np.ndarray:
    """
    Fuse all signals into a single feature vector for XGBoost.

    Args:
        query_embedding:   Shape (384,) — encoder embedding of current prompt.
        context_embedding: Shape (384,) — mean of last 5 user query embeddings.
        prompt:            Original prompt string (used for scalar signals).

    Returns:
        np.ndarray of shape (772,), dtype float32.
    """
    scalars = np.array(
        [
            float(len(prompt)),          # prompt length (chars)
            _code_score(prompt),         # code keyword density [0,1]
            _math_score(prompt),         # math keyword density [0,1]
            _retrieval_score(prompt),    # needs live data? 0 or 1
        ],
        dtype=np.float32,
    )

    return np.concatenate(
        [
            query_embedding.astype(np.float32),
            context_embedding.astype(np.float32),
            scalars,
        ]
    )


FEATURE_DIM = 384 + 384 + 4   # = 772
