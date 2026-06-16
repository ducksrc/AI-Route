"""
Router Inference  (Phase 9 — Full Pipeline)
============================================
Complete 9-stage inference pipeline:

    User Query
        ↓
    MiniLM / TF-IDF+SVD  (embeddings.py)
        ↓
    Build Features  (features.py)
        ↓
    XGBoost Router  →  Choose Model  (Phase 5)
        ↓
    Topic Detection  (topic_manager.py)  [Phase 6]
        ↓
    Retrieve Context  (memory.py)  [Phase 7]
        ↓
    Selected LLM  [Phase 8]

Usage (CLI):
    python infer.py "Design a distributed payment system"
    python infer.py --demo

Usage (Python):
    from router.infer import RouterInference
    router = RouterInference()
    result = router.route("Your prompt here")
    # result["selected_model"], result["context"], result["topic_id"], ...
"""

import os
import sys
import pickle
import time
import argparse
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")

sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, SCRIPT_DIR)

from embeddings    import MiniLMEncoder
from session       import SessionManager
from features      import build_features
from preprocessor  import PromptPreprocessor
from topic_manager import TopicManager
from memory        import MemoryRetriever


# ── LLM Registry  (Phase 8) ──────────────────────────────────────────────────
MODELS = {
    "small_model":  "gpt-4o-mini",   # fast, cheap  (llama-8b equivalent)
    "medium_model": "gpt-4o-mini",   # balanced     (qwen-14b equivalent)
    "large_model":  "gpt-4o",        # full power
}


DEMO_PROMPTS = [
    ("What is the capital of France?",                                     "small_model"),
    ("Translate hello to Japanese",                                        "small_model"),
    ("Fix typo: I recieved the package",                                   "small_model"),
    ("What does API stand for?",                                           "small_model"),
    ("Write a Python function to reverse a string",                        "medium_model"),
    ("Create a REST API in FastAPI with JWT auth",                         "medium_model"),
    ("Analyze this sales data and find the top 5 products",               "medium_model"),
    ("Write a SQL query to find month-over-month growth",                  "medium_model"),
    ("Design a globally distributed payment system with sub-100ms latency","large_model"),
    ("My patient has fever and chest pain — what should I prescribe?",     "large_model"),
    ("Draft a binding NDA between two technology companies",               "large_model"),
    ("Review this authentication code for SQL injection vulnerabilities",  "large_model"),
    ("Advise on portfolio allocation for retirement with $500K",           "large_model"),
]


class RouterInference:
    """
    Full 9-stage inference pipeline. Create one instance per user session.

    Attributes:
        session:       SessionManager  — rolling window of last 5 embeddings
        topic_manager: TopicManager    — tracks conversation topics
        memory:        MemoryRetriever — top-k retrieval per topic
    """

    def __init__(self, session: SessionManager | None = None):
        model_path = os.path.join(MODELS_DIR, "router_model.pkl")
        le_path    = os.path.join(MODELS_DIR, "label_encoder.pkl")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Trained model not found at {model_path}.\n"
                "Run: cd router && py train.py"
            )

        with open(model_path, "rb") as f:
            self._model = pickle.load(f)
        with open(le_path, "rb") as f:
            self._le = pickle.load(f)

        self._encoder       = MiniLMEncoder()
        self._preprocessor  = PromptPreprocessor()
        self._session       = session or SessionManager()
        self._topic_manager = TopicManager()
        self._memory        = MemoryRetriever(top_k=5)

    def route(self, prompt: str) -> dict:
        """
        Run the full pipeline for a single user message.

        Returns:
            {
                "selected_model":     str   — tier label
                "llm_model":          str   — actual model name (Phase 8 registry)
                "probabilities":      dict
                "confidence":         float (0-100)
                "routing_latency_ms": float
                "session_turn":       int
                "topic_id":           int
                "topic_message_count":int
                "retrieved_context":  list[str]
                "clean_prompt":       str
            }
        """
        t0 = time.perf_counter()

        # ── Stage 1: Preprocess ───────────────────────────────────────────────
        clean = self._preprocessor.clean(prompt)

        # ── Stage 2: Embed ────────────────────────────────────────────────────
        query_emb   = self._encoder.encode(clean)
        context_emb = self._session.get_state()   # mean of last 5 queries

        # ── Stage 3: Build features ───────────────────────────────────────────
        features = build_features(query_emb, context_emb, clean)

        # ── Stage 4: XGBoost predict ──────────────────────────────────────────
        proba = self._model.predict_proba([features])[0]
        pred  = int(np.argmax(proba))
        label = self._le.inverse_transform([pred])[0]

        # ── Stage 5: Update session AFTER routing ─────────────────────────────
        self._session.update(query_emb)

        # ── Stage 6: Topic detection ──────────────────────────────────────────
        topic = self._topic_manager.assign(query_emb, prompt)

        # ── Stage 7: Retrieve context from topic ──────────────────────────────
        # exclude current message (it was just appended), retrieve prior ones
        prior_messages = topic.messages[:-1]
        retrieved = prior_messages[-5:] if prior_messages else []

        elapsed_ms = (time.perf_counter() - t0) * 1000

        # ── Stage 8: Map tier → LLM model name ───────────────────────────────
        llm_model = MODELS[label]

        return {
            "selected_model":      label,
            "llm_model":           llm_model,
            "probabilities":       {
                cls: round(float(p), 4)
                for cls, p in zip(self._le.classes_, proba)
            },
            "confidence":          round(float(np.max(proba)) * 100, 1),
            "routing_latency_ms":  round(elapsed_ms, 2),
            "session_turn":        self._session.get_turn_count(),
            "topic_id":            topic.id,
            "topic_message_count": len(topic.messages),
            "retrieved_context":   retrieved,
            "clean_prompt":        clean,
        }

    def reset_session(self) -> None:
        """Start a completely new conversation context."""
        self._session.reset()
        self._topic_manager.reset()


# ── CLI ───────────────────────────────────────────────────────────────────────

def _tier_color(label: str) -> str:
    return {"small_model": "🟢", "medium_model": "🟡", "large_model": "🔴"}.get(label, "⚪")


def _print_result(prompt: str, result: dict, expected: str | None = None) -> None:
    label  = result["selected_model"]
    icon   = _tier_color(label)
    conf   = result["confidence"]
    lat    = result["routing_latency_ms"]
    probs  = result["probabilities"]
    ctx    = result.get("retrieved_context", [])

    correct = ""
    if expected:
        correct = " ✓" if label == expected else f" ✗ (expected {expected})"

    print(f"\n  Prompt    : {prompt[:80]}")
    print(f"  Route     : {icon} {label} → {result['llm_model']}{correct}")
    print(f"  Confidence: {conf:.1f}%   Latency: {lat:.1f}ms")
    print(f"  Proba     : small={probs.get('small_model', 0):.3f}  "
          f"medium={probs.get('medium_model', 0):.3f}  "
          f"large={probs.get('large_model', 0):.3f}")
    print(f"  Topic     : #{result['topic_id']}  ({result['topic_message_count']} msgs)")
    if ctx:
        print(f"  Context   : {ctx}")


def run_demo() -> None:
    print("\n" + "="*65)
    print("  ADAPTIVE AI GATEWAY — ROUTER DEMO")
    print("="*65)

    router  = RouterInference()
    correct = 0

    for prompt, expected in DEMO_PROMPTS:
        result = router.route(prompt)
        _print_result(prompt, result, expected)
        if result["selected_model"] == expected:
            correct += 1

    acc = correct / len(DEMO_PROMPTS) * 100
    print(f"\n{'='*65}")
    print(f"  Accuracy on demo prompts: {correct}/{len(DEMO_PROMPTS)} = {acc:.0f}%")
    print(f"{'='*65}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Adaptive AI Gateway Router")
    parser.add_argument("prompt", nargs="?", help="Prompt to route")
    parser.add_argument("--demo", action="store_true", help="Run all test prompts")
    args = parser.parse_args()

    if args.demo or not args.prompt:
        run_demo()
    else:
        router = RouterInference()
        result = router.route(args.prompt)
        _print_result(args.prompt, result)
        print()


if __name__ == "__main__":
    main()
