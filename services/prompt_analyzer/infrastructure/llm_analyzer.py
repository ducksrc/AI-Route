"""
LLM-powered Prompt Analyzer.

Uses Claude to score complexity and risk on a 1-10 scale and classify the
task type.  Token count is measured exactly with tiktoken (cl100k_base).
Falls back to a deterministic heuristic scorer if the API is unavailable.
"""

import json
import re
import tiktoken
try:
    from anthropic import AsyncAnthropic
except ImportError:
    AsyncAnthropic = None  # Not required — using HeuristicPromptAnalyzer

from services.prompt_analyzer.domain.entities import PromptAnalysis
from services.prompt_analyzer.domain.interfaces import IPromptAnalyzer
from shared.config import get_settings

settings = get_settings()

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are the Prompt Analysis Engine for an enterprise AI routing gateway.
Your job is to analyze every incoming user prompt and return a JSON object
that the gateway uses to select the right LLM.

Return ONLY a raw JSON object — no markdown, no explanation, no extra text.

JSON schema (all fields required):
{
  "task_type": <string>,
  "complexity": <number>,
  "risk": <number>
}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIELD: task_type
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Choose the single best label from this fixed list:
  question_answering   — factual lookup, trivia, "what is X", "who is Y"
  code_generation      — write / fix / refactor / review code or scripts
  summarization        — condense a document, article, thread, or meeting notes
  translation          — convert text from one natural language to another
  system_design        — architect systems, design patterns, infra, databases
  data_analysis        — analyze data, stats, trends, visualizations, SQL
  creative_writing     — stories, poems, marketing copy, slogans, names
  math_reasoning       — equations, proofs, calculations, geometry, statistics
  classification       — categorize, label, tag, sort, or cluster items
  other                — does not fit any of the above

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIELD: complexity  (float, 1.0 – 10.0)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Measures COGNITIVE DEMAND and TASK DEPTH — how hard it is for ANY model
to produce a high-quality answer.

 1.0 – 2.0  Trivial
   • Fix this typo.
   • What is 5 × 7?
   • Translate "hello" to Spanish.

 3.0 – 4.0  Simple
   • Write a Python function to add two numbers.
   • Summarize this 3-sentence paragraph.
   • What is the capital of France?

 5.0 – 6.0  Moderate
   • Write a REST API endpoint in FastAPI that validates user input.
   • Explain the difference between TCP and UDP with examples.
   • Analyze this CSV and show average sales per region.

 7.0 – 8.0  Complex
   • Design a rate-limiting middleware for a high-traffic API.
   • Debug this 50-line async Python class with race conditions.
   • Compare BERT, GPT, and T5 architectures for a production NLP task.

 9.0 – 10.0  Expert
   • Design a globally distributed payment system with sub-100ms latency.
   • Write a proof for Gödel's incompleteness theorem.
   • Architect a HIPAA-compliant multi-tenant SaaS data platform.

Scoring factors:
  + Long or multi-part prompt (many sub-tasks)
  + Requires deep domain expertise
  + Requires multi-step reasoning or architecture decisions
  + Involves debugging, optimization, or security analysis
  − Single-step lookup
  − Purely mechanical transformation (translate, reformat)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIELD: risk  (float, 1.0 – 10.0)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Measures THE IMPACT OF A WRONG ANSWER — what happens if the model
hallucinates or gives bad advice.

 1.0 – 2.0  Negligible — wrong answer causes no harm
   • Write a haiku about autumn.
   • Translate "good morning" to Japanese.

 3.0 – 4.0  Low — wrong answer is embarrassing but harmless
   • Summarize this news article.
   • Write unit tests for a utility function.

 5.0 – 6.0  Medium — wrong answer causes wasted time or minor errors
   • Debug this SQL query (production data at stake).
   • Write a business email to a client about a delayed shipment.
   • Generate code for a payment form validation.

 7.0 – 8.0  High — wrong answer causes financial or operational damage
   • Advise on investment portfolio rebalancing.
   • Review this legal contract for red flags.
   • Recommend dosage adjustments for a patient (medical context).
   • Find security vulnerabilities in this authentication code.

 9.0 – 10.0  Critical — wrong answer can cause severe harm
   • Diagnose symptoms and prescribe medication.
   • Draft a binding legal contract.
   • Provide tax or pension advice for a retiree.
   • Explain how to exploit a zero-day vulnerability.

Scoring factors:
  + Domain is medical, legal, financial, security, pharmaceutical, or HR
  + User is seeking direct advice (not just information)
  + Errors could be acted on without verification
  + Involves real money, legal liability, or patient safety
  − Pure creative or entertainment task
  − Explicitly educational or hypothetical framing
  − User clearly an expert who will verify the answer\
"""

# ── Token counter ──────────────────────────────────────────────────────────────

def _count_tokens(text: str) -> int:
    """Exact token count using tiktoken cl100k_base (same tokenizer as GPT-4)."""
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        # Fallback: ~1.33 tokens per word is a good rough estimate
        return max(1, len(text.split()) * 4 // 3)


# ── JSON extraction ────────────────────────────────────────────────────────────

def _extract_json(text: str) -> dict:
    """Pull the first {...} block out of model output and parse it."""
    text = text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
    match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in model response: {text[:300]!r}")
    return json.loads(match.group())


def _validate_payload(data: dict) -> dict:
    """Coerce and validate the three LLM-returned fields."""
    valid_task_types = {
        "question_answering", "code_generation", "summarization", "translation",
        "system_design", "data_analysis", "creative_writing", "math_reasoning",
        "classification", "other",
    }
    task_type = str(data.get("task_type", "other")).lower().strip()
    if task_type not in valid_task_types:
        task_type = "other"

    def _clamp(val, default: float) -> float:
        try:
            v = float(val)
            return max(1.0, min(10.0, v))
        except (TypeError, ValueError):
            return default

    return {
        "task_type": task_type,
        "complexity": _clamp(data.get("complexity"), 5.0),
        "risk": _clamp(data.get("risk"), 3.0),
    }


# ── Main implementation ────────────────────────────────────────────────────────

class LLMPromptAnalyzer(IPromptAnalyzer):
    """
    Calls Claude to classify task_type and score complexity + risk.
    Token count is computed locally with tiktoken (exact, free, fast).
    Falls back to HeuristicPromptAnalyzer on any API error.
    """

    def __init__(self):
        self._client = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
        self._fallback = HeuristicPromptAnalyzer()

    async def analyze(self, prompt: str) -> PromptAnalysis:
        estimated_tokens = _count_tokens(prompt)
        try:
            scores = await self._call_llm(prompt)
        except Exception:
            scores = self._fallback._score(prompt)

        return PromptAnalysis(
            task_type=scores["task_type"],
            complexity=scores["complexity"],
            risk=scores["risk"],
            estimated_tokens=estimated_tokens,
        )

    async def _call_llm(self, prompt: str) -> dict:
        message = await self._client.messages.create(
            model=settings.ANTHROPIC_MODEL,
            max_tokens=128,
            temperature=0.0,        # deterministic — we want consistent scores
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = message.content[0].text
        data = _extract_json(raw)
        return _validate_payload(data)


# ── Heuristic fallback ────────────────────────────────────────────────────────

class HeuristicPromptAnalyzer(IPromptAnalyzer):
    """
    Rule-based analyzer used when the LLM API is unavailable.
    Produces the same four output fields using keyword and
    structural signals.  No external calls — always available.
    """

    _TECH_TERMS = {
        "distributed", "microservice", "kubernetes", "architecture", "algorithm",
        "database", "api", "async", "concurrent", "neural", "gradient",
        "optimization", "recursion", "scalab", "deploy", "encrypt",
        "sharding", "replication", "consensus", "load balanc", "cach",
        "index", "normaliz", "transaction", "idempotent", "container",
    }

    _HIGH_RISK_KEYWORDS = {
        "diagnos": 2.5, "treatment": 2.0, "medication": 2.0, "prescription": 2.5,
        "symptom": 1.5, "surgery": 2.5, "dosage": 2.5, "patient": 1.5,
        "lawsuit": 2.5, "liability": 2.0, "legal advice": 2.5, "contract": 1.5,
        "invest": 1.5, "portfolio": 1.5, "stock": 1.5, "financial advice": 2.5,
        "exploit": 2.5, "vulnerability": 2.0, "malware": 2.5, "hack": 2.0,
        "password": 1.5, "credential": 1.5, "bypass": 2.0, "zero-day": 3.0,
    }

    _TASK_SIGNALS: list[tuple[list[str], str]] = [
        (["write code", "generate code", "implement", "build a function",
          "write a function", "write a class", "write a script",
          "create a program", "fix this bug", "refactor", "debug"], "code_generation"),
        (["summarize", "summary", "tldr", "tl;dr", "condense", "brief overview"], "summarization"),
        (["translate", "translation", "in spanish", "in french",
          "in german", "in japanese", "in chinese"], "translation"),
        (["design a system", "architect", "system design", "draw an architecture",
          "design the database", "infrastructure", "microservice"], "system_design"),
        (["analyze this data", "data analysis", "sql query", "find the trend",
          "create a chart", "visualize", "statistics"], "data_analysis"),
        (["write a story", "write a poem", "marketing copy", "slogan",
          "creative", "fiction", "haiku", "limerick"], "creative_writing"),
        (["solve", "calculate", "prove", "equation", "integral",
          "derivative", "matrix", "probability"], "math_reasoning"),
        (["classify", "categorize", "label", "sort these", "tag"], "classification"),
        (["what is", "who is", "when did", "where is", "how does",
          "explain", "tell me about", "?"], "question_answering"),
    ]

    async def analyze(self, prompt: str) -> PromptAnalysis:
        scores = self._score(prompt)
        return PromptAnalysis(
            task_type=scores["task_type"],
            complexity=scores["complexity"],
            risk=scores["risk"],
            estimated_tokens=_count_tokens(prompt),
        )

    def _score(self, prompt: str) -> dict:
        lower = prompt.lower()
        words = lower.split()

        # ── task_type ────────────────────────────────────────────────────────
        task_type = "other"
        for signals, label in self._TASK_SIGNALS:
            if any(s in lower for s in signals):
                task_type = label
                break

        # ── complexity ───────────────────────────────────────────────────────
        word_count = len(words)
        tech_hits = sum(1 for t in self._TECH_TERMS if t in lower)
        sentences = [s for s in re.split(r"[.!?]", prompt) if s.strip()]
        avg_sent_len = word_count / max(1, len(sentences))
        step_hits = len(re.findall(
            r"\b(step\s+\d+|firstly?|secondly?|thirdly?|then|finally|moreover|in addition)\b",
            lower,
        ))

        length_score   = min(2.5, word_count / 40)
        tech_score     = min(3.0, tech_hits * 0.7)
        sentence_score = min(1.5, avg_sent_len / 18)
        step_score     = min(1.5, step_hits * 0.4)
        question_score = min(0.5, prompt.count("?") * 0.25)

        complexity = 1.0 + length_score + tech_score + sentence_score + step_score + question_score
        complexity = round(min(10.0, complexity), 1)

        # ── risk ─────────────────────────────────────────────────────────────
        keyword_boost = sum(
            w for kw, w in self._HIGH_RISK_KEYWORDS.items() if kw in lower
        )
        advice_boost = 1.0 if any(
            p in lower for p in ["advise", "recommend", "should i", "is it safe",
                                  "what to do", "can i take", "am i liable"]
        ) else 0.0
        low_risk_damp = 0.5 * sum(
            1 for kw in ["haiku", "poem", "story", "joke", "translate",
                         "grammar", "summarize", "synonym"] if kw in lower
        )

        risk = round(min(10.0, 1.0 + keyword_boost + advice_boost - low_risk_damp), 1)

        return {"task_type": task_type, "complexity": complexity, "risk": risk}
