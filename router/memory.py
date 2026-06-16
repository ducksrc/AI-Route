"""
Memory Retrieval  (Phase 7)
============================
Retrieves relevant context from the current topic only.
Router and memory are kept separate — this module is purely
responsible for building the context window sent to the LLM.

Flow:
    User Query
        ↓
    Topic Detection  (TopicManager)
        ↓
    Topic Chosen
        ↓
    Retrieve Top K Messages   ← this module
        ↓
    Selected LLM

Key design decision:
    Only retrieve from the chosen topic — never search the whole
    conversation history. This keeps context tight and relevant.

Usage:
    memory = MemoryRetriever(top_k=5)
    messages = memory.retrieve(topic)
    # → ["What is Flask?", "How do I add JWT auth?", ...]
"""

from __future__ import annotations

from topic_manager import Topic, TopicManager


class MemoryRetriever:
    """
    Retrieves the last top_k messages from the current topic.

    Args:
        top_k: Number of messages to retrieve (default 5).
    """

    def __init__(self, top_k: int = 5) -> None:
        self.top_k = top_k

    def retrieve(self, topic: Topic) -> list[str]:
        """
        Return the last `top_k` user messages from `topic`.

        Args:
            topic: The Topic assigned by TopicManager.

        Returns:
            List of up to top_k message strings (oldest first).
        """
        return topic.messages[-self.top_k :]

    def build_context_string(self, topic: Topic) -> str:
        """
        Format retrieved messages as a plain-text context block
        ready to prepend to the LLM prompt.

        Example output:
            [Context from current topic]
            1. What is Flask?
            2. How do I add JWT auth?
        """
        messages = self.retrieve(topic)
        if not messages:
            return ""
        lines = "\n".join(f"{i+1}. {m}" for i, m in enumerate(messages))
        return f"[Context from current topic]\n{lines}\n"
