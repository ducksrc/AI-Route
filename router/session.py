"""
Session State Manager  (Phase 3)
=================================
Stores the last 5 user query embeddings in a rolling window.
Context embedding = mean of those embeddings (384-dim).

Design:
- Only USER queries are stored (not assistant replies)
- deque(maxlen=5) — oldest entry drops automatically
- Mean over the window gives a stable "recent topic" signal
"""

from collections import deque
import numpy as np


class SessionManager:
    """
    Rolling context window: last N user query embeddings → mean.

    Usage:
        session = SessionManager()
        emb = encoder.encode("my query")
        ctx = session.get_state()           # context_embedding
        session.update(emb)                 # call AFTER routing
    """

    DIM     = 384
    MAXLEN  = 5

    def __init__(self, maxlen: int = MAXLEN, dim: int = DIM):
        self._dim     = dim
        self._history: deque[np.ndarray] = deque(maxlen=maxlen)
        self._turn_count = 0

    # ── Public API ────────────────────────────────────────────────────────────

    def get_state(self) -> np.ndarray:
        """Mean of last N query embeddings → 384-dim context vector."""
        if not self._history:
            return np.zeros(self._dim, dtype=np.float32)
        return np.mean(list(self._history), axis=0).astype(np.float32)

    def get_turn_count(self) -> int:
        """Number of user turns so far in this session."""
        return self._turn_count

    def update(self, query_embedding: np.ndarray) -> None:
        """Push new embedding into the window. Call AFTER routing."""
        self._history.append(query_embedding.astype(np.float32))
        self._turn_count += 1

    def reset(self) -> None:
        """Clear all history (start new session)."""
        self._history.clear()
        self._turn_count = 0

    def reset(self) -> None:
        """Reset session to initial state (new conversation)."""
        self._session_embedding = np.zeros(self.DIM, dtype=np.float32)
        self._turn_count        = 0
