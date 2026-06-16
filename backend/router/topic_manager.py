"""
Topic Manager  (Phase 6)
=========================
Detects and manages conversation topics.

Similarity metric: Jaccard on content words (stop-word filtered).
This works with TF-IDF+SVD encoders which produce near-zero cosine
similarity even for semantically related short prompts.
(When MiniLM is available, swap _similarity() to use cosine.)

Rules:
    similarity(query, topic) > SAME_THRESHOLD  →  same topic
    similarity(query, topic) < NEW_THRESHOLD   →  new topic
    between the two                            →  assign to closest

Each topic stores:
    id          — unique integer
    embedding   — running centroid of assigned embeddings (for future use)
    messages    — list of raw user messages in this topic

Usage:
    tm = TopicManager()
    topic = tm.assign(embedding, "What is Flask?")
    context = tm.get_context(topic, top_k=5)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Common English stop words to ignore during overlap scoring
_STOP_WORDS = {
    "a","an","the","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","will","would","could",
    "should","may","might","shall","can","need","dare","ought",
    "i","me","my","we","our","you","your","he","his","she","her",
    "it","its","they","their","them","this","that","these","those",
    "what","which","who","whom","how","when","where","why",
    "in","on","at","to","for","of","with","by","from","up","about",
    "into","through","during","before","after","above","below",
    "and","but","or","nor","so","yet","both","either","neither",
    "not","no","nor","if","then","else","than","too","very","just",
    "get","give","make","use","go","come","take","know","see","look",
    "want","tell","ask","seem","feel","try","leave","call","keep",
    "let","put","mean","become","show","lead","live","stand","turn",
}


def _content_words(text: str) -> set[str]:
    """Extract lowercase content words (len≥3, not stop words)."""
    tokens = re.findall(r"[a-z]{3,}", text.lower())
    return {t for t in tokens if t not in _STOP_WORDS}


@dataclass
class Topic:
    id: int
    embedding: np.ndarray          # running centroid (384-dim)
    messages: list[str] = field(default_factory=list)
    _words: set[str] = field(default_factory=set, repr=False)  # union of content words
    _count: int = field(default=1, repr=False)


class TopicManager:
    """
    Assigns each user query to a topic bucket using word-overlap similarity.

    Thresholds:
        SAME_THRESHOLD = 0.20   → merge into existing topic (raised from 0.12)
        NEW_THRESHOLD  = 0.06   → create new topic (raised from 0.03)

    The previous values (0.12 / 0.03) were too low, causing every prompt to
    land in the same topic regardless of content.  The new values ensure that
    semantically distinct queries (e.g. "capital of France" vs "write Python
    code") correctly form separate topics.
    """

    SAME_THRESHOLD = 0.20
    NEW_THRESHOLD  = 0.06

    def __init__(self) -> None:
        self._topics: list[Topic] = []
        self._current: Optional[Topic] = None
        self._next_id = 0

    # ── Public API ────────────────────────────────────────────────────────────

    @property
    def topics(self) -> list[Topic]:
        return self._topics

    @property
    def current_topic(self) -> Optional[Topic]:
        return self._current

    def assign(self, embedding: np.ndarray, message: str) -> Topic:
        """
        Assign a query embedding + message to a topic.
        Returns the Topic it was assigned to (new or existing).
        """
        if not self._topics:
            return self._new_topic(embedding, message)

        query_words = _content_words(message)

        sims = [(self._similarity(query_words, t), t) for t in self._topics]
        best_sim, best_topic = max(sims, key=lambda x: x[0])

        if best_sim >= self.SAME_THRESHOLD:
            # Same topic — update centroid and word set
            n = best_topic._count
            best_topic.embedding = (
                (best_topic.embedding * n + embedding) / (n + 1)
            ).astype(np.float32)
            best_topic._count += 1
            best_topic._words |= query_words
            best_topic.messages.append(message)
            self._current = best_topic

        elif best_sim < self.NEW_THRESHOLD:
            return self._new_topic(embedding, message)

        else:
            # Ambiguous — assign to closest without updating centroid
            best_topic.messages.append(message)
            best_topic._words |= query_words
            self._current = best_topic

        return self._current

    def get_context(self, topic: Topic, top_k: int = 5) -> list[str]:
        """Return the last top_k messages from the given topic."""
        return topic.messages[-top_k:]

    def reset(self) -> None:
        self._topics.clear()
        self._current = None
        self._next_id = 0

    # ── Private helpers ───────────────────────────────────────────────────────

    def _new_topic(self, embedding: np.ndarray, message: str) -> Topic:
        topic = Topic(
            id=self._next_id,
            embedding=embedding.copy().astype(np.float32),
            messages=[message],
            _words=_content_words(message),
            _count=1,
        )
        self._topics.append(topic)
        self._next_id += 1
        self._current = topic
        return topic

    @staticmethod
    def _similarity(query_words: set[str], topic: Topic) -> float:
        """Jaccard similarity between query words and topic's accumulated word set."""
        if not query_words or not topic._words:
            return 0.0
        intersection = len(query_words & topic._words)
        union = len(query_words | topic._words)
        return intersection / union if union > 0 else 0.0
