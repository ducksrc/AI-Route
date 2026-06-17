"""
Conversation Store  (in-memory, per-session)
=============================================
Keeps a bounded, in-memory transcript of each conversation so the routed LLM
receives the context of past turns. Sessions are keyed by a client-supplied
``session_id`` (falling back to a single shared session when none is given).

Only the recent turns are kept (rolling window) to bound memory and token cost.
This store is process-local and ephemeral — it is intentionally not persisted.
"""

from __future__ import annotations

import threading
from collections import OrderedDict, deque
from typing import Deque, Dict, List, Optional, Tuple

# A single transcript turn: (role, content) where role is "user" or "assistant".
Turn = Tuple[str, str]

_DEFAULT_SESSION = "__default__"


class ConversationStore:
    """Thread-safe, bounded in-memory transcript store keyed by session id."""

    def __init__(self, max_turns: int = 10, max_sessions: int = 500) -> None:
        # max_turns counts individual messages (user + assistant), not pairs.
        self._max_turns = max_turns
        self._max_sessions = max_sessions
        self._sessions: "OrderedDict[str, Deque[Turn]]" = OrderedDict()
        self._lock = threading.Lock()

    # ── Public API ────────────────────────────────────────────────────────────

    def get_history(self, session_id: Optional[str]) -> List[Turn]:
        """Return the recorded turns for a session (oldest first)."""
        key = session_id or _DEFAULT_SESSION
        with self._lock:
            turns = self._sessions.get(key)
            return list(turns) if turns else []

    def append(self, session_id: Optional[str], role: str, content: str) -> None:
        """Append a turn, creating the session and evicting old ones as needed."""
        key = session_id or _DEFAULT_SESSION
        with self._lock:
            turns = self._sessions.get(key)
            if turns is None:
                turns = deque(maxlen=self._max_turns)
                self._sessions[key] = turns
                # Evict the least-recently-used session if over capacity.
                while len(self._sessions) > self._max_sessions:
                    self._sessions.popitem(last=False)
            turns.append((role, content))
            self._sessions.move_to_end(key)

    def reset(self, session_id: Optional[str]) -> None:
        """Clear a single session's history."""
        key = session_id or _DEFAULT_SESSION
        with self._lock:
            self._sessions.pop(key, None)

    def build_system_prompt(self, session_id: Optional[str]) -> Optional[str]:
        """
        Render the prior conversation as a system prompt so the routed model has
        context of past turns. Returns ``None`` when there is no history yet.
        """
        history = self.get_history(session_id)
        if not history:
            return None

        lines = [
            "You are continuing an ongoing conversation. "
            "Use the prior turns below for context; do not repeat them verbatim.",
            "",
            "[Conversation so far]",
        ]
        for role, content in history:
            speaker = "User" if role == "user" else "Assistant"
            lines.append(f"{speaker}: {content}")
        return "\n".join(lines)
