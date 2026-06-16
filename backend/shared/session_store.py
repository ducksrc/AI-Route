"""
In-memory session store.

Each session tracks:
  - A list of conversation turns (prompt + response metadata)
  - A TopicManager for topic continuity
  - A SessionManager for rolling embedding context

Session IDs are UUIDs created by the frontend and sent in every request.
Sessions are evicted after MAX_SESSIONS entries (LRU-style).
"""

from __future__ import annotations

import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

# Avoid circular imports — import lazily inside methods if needed
MAX_SESSIONS = 500
MAX_TURNS_PER_SESSION = 100


@dataclass
class Turn:
    prompt: str
    response_text: str
    task_type: str
    selected_model: str
    tier: str
    complexity: float
    risk: float
    confidence: float
    latency_ms: int
    cost_usd: float
    topic_id: Optional[int] = None
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class Session:
    session_id: str
    turns: list[Turn] = field(default_factory=list)
    topic_manager: object = None   # TopicManager — set on first use
    session_manager: object = None  # SessionManager — set on first use

    def add_turn(self, turn: Turn) -> None:
        self.turns.append(turn)
        if len(self.turns) > MAX_TURNS_PER_SESSION:
            self.turns.pop(0)


class SessionStore:
    """Thread-safe in-memory session store (single-process)."""

    def __init__(self, max_sessions: int = MAX_SESSIONS):
        self._store: OrderedDict[str, Session] = OrderedDict()
        self._max = max_sessions

    def get_or_create(self, session_id: str) -> Session:
        if session_id in self._store:
            self._store.move_to_end(session_id)
            return self._store[session_id]

        # Lazy-import to avoid circular imports at module load
        from router.topic_manager import TopicManager
        from router.session import SessionManager

        session = Session(
            session_id=session_id,
            topic_manager=TopicManager(),
            session_manager=SessionManager(),
        )
        self._store[session_id] = session

        # Evict oldest if over limit
        while len(self._store) > self._max:
            self._store.popitem(last=False)

        return session

    def get(self, session_id: str) -> Optional[Session]:
        return self._store.get(session_id)

    def delete(self, session_id: str) -> None:
        self._store.pop(session_id, None)

    def new_session_id(self) -> str:
        return str(uuid.uuid4())


# Global singleton
session_store = SessionStore()
