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
    Produces the same four output fields using keyword and structural signals.
    No external calls — always available.

    Routing targets (score = 0.4×complexity + 0.4×risk + 0.2×context):
        SMALL  → score 0–3   (simple Q&A, translations)
        MEDIUM → score 3–6   (code tasks, data analysis)
        LARGE  → score 6–10  (system design, medical, legal, security)
    """

    # ── Task detection: regex word-boundary patterns (order matters) ──────────
    _TASK_PATTERNS: list[tuple[re.Pattern, str]] = [
        # system_design — checked before code_generation to avoid misclassification
        (re.compile(
            r"\b(design|architect|architecture|system design|distributed system"
            r"|microservice|infrastructure|scalab|kubernetes|cloud|deployment"
            r"|data model|schema design|database design|high.availab|fault.toleran"
            r"|load balanc|sharding|replication|event.driven|cqrs|saga pattern)\b",
            re.I), "system_design"),
        # code_generation
        (re.compile(
            r"\b(write|implement|create|build|generate|code|function|class|script"
            r"|program|api|endpoint|fix|debug|refactor|optimize|test|unit test"
            r"|regex|algorithm|sort|parse|compile)\b.{0,40}\b(code|function|class"
            r"|script|program|api|endpoint|query|solution|implementation)\b"
            r"|def |import |class |SELECT |INSERT |UPDATE |DELETE \b"
            r"|\.(py|js|ts|sql|sh|yaml|yml)\b",
            re.I | re.S), "code_generation"),
        # fallback code signals
        (re.compile(
            r"\b(implement|refactor|debug|fix this (bug|error|code)|write a (function|class|script"
            r"|program)|build a (function|class|api)|create a (function|class|script))\b",
            re.I), "code_generation"),
        # data_analysis
        (re.compile(
            r"\b(analyze|analysis|sql query|find the trend|chart|visualize|statistics"
            r"|dataset|dataframe|pandas|spark|bigquery|aggregat|group by|pivot)\b",
            re.I), "data_analysis"),
        # summarization
        (re.compile(
            r"\b(summarize|summary|tldr|tl;dr|condense|brief overview|key points)\b",
            re.I), "summarization"),
        # translation
        (re.compile(
            r"\b(translate|translation)\b|\bin (spanish|french|german|japanese|chinese"
            r"|portuguese|arabic|hindi|korean|italian|russian)\b",
            re.I), "translation"),
        # math_reasoning
        (re.compile(
            r"\b(solve|calculate|prove|equation|integral|derivative|matrix|probability"
            r"|theorem|formula|geometry|algebra|calculus|statistics|regression)\b",
            re.I), "math_reasoning"),
        # creative_writing
        (re.compile(
            r"\b(write a (story|poem|haiku|limerick|essay|blog|email|letter|slogan)"
            r"|creative writing|fiction|marketing copy|product description|tagline)\b",
            re.I), "creative_writing"),
        # classification
        (re.compile(
            r"\b(classify|categorize|label|sort (these|the)|tag|group these)\b",
            re.I), "classification"),
        # question_answering (catch-all factual)
        (re.compile(
            r"\b(what is|what are|who is|when did|where is|how does|how do|explain"
            r"|tell me about|difference between|compare|define|describe)\b",
            re.I), "question_answering"),
    ]

    # ── Complexity signals ────────────────────────────────────────────────────
    # Each tuple: (regex, score_to_add)
    _COMPLEXITY_SIGNALS: list[tuple[re.Pattern, float]] = [
        # Expert-level architecture / distributed systems
        (re.compile(
            r"\b(distributed|microservice|kubernetes|kafka|event.driven|cqrs"
            r"|consensus|raft|paxos|saga|circuit.breaker|service.mesh|istio"
            r"|globally|multi.region|multi.tenant|sharding|replication|partition"
            r"|horizontal.scal|auto.scal|zero.downtime|blue.green|canary)\b", re.I), 3.5),
        # Complex software patterns
        (re.compile(
            r"\b(race condition|deadlock|concurren|async|thread.safe|atomic"
            r"|optimize|performance|bottleneck|profil|memory leak|cache invalidat"
            r"|index strategy|query plan|n\+1|orm|batch process)\b", re.I), 2.5),
        # Technical architecture keywords
        (re.compile(
            r"\b(api.gateway|load balanc|reverse.proxy|cdn|oauth|jwt|rbac|saml"
            r"|encryption|tls|ssl|certificate|hashing|salt|bcrypt|key.rotation"
            r"|hipaa|gdpr|pci.dss|soc2|compliance|audit.log)\b", re.I), 2.0),
        # Data engineering / ML
        (re.compile(
            r"\b(machine learning|neural network|deep learning|transformer|bert"
            r"|llm|embedding|fine.tun|training|gradient|backprop|hyperparameter"
            r"|pipeline|etl|data warehouse|lakehouse|feature.store|vector.db)\b", re.I), 2.5),
        # Code complexity (algorithms, data structures)
        (re.compile(
            r"\b(dynamic programming|graph (algorithm|traversal)|tree (traversal|balance)"
            r"|binary search|hash map|trie|heap|segment tree|union.find"
            r"|time complexity|space complexity|big.o|amortized)\b", re.I), 2.0),
        # API / backend development signals
        (re.compile(
            r"\b(endpoint|fastapi|flask|django|express|rest api|graphql|websocket"
            r"|file upload|validation|middleware|authentication|authorization"
            r"|crud|orm|sqlalchemy|prisma|mongoose|database migration"
            r"|unit test|integration test|mock|pytest|jest)\b", re.I), 1.5),
        # Multi-part/multi-constraint prompts
        (re.compile(r"\b(with|including|and also|as well as|additionally|furthermore"
                    r"|moreover|requirements?|constraints?|specifications?)\b", re.I), 0.5),
        # Long prompts naturally have more sub-tasks (applied via word count separately)
    ]

    # ── Risk signals: (pattern, weight) ──────────────────────────────────────
    _RISK_SIGNALS: list[tuple[re.Pattern, float]] = [
        # Critical medical
        (re.compile(
            r"\b(prescribe|prescription|dosage|dose|medication|drug|treatment"
            r"|diagnos|symptom|patient|surgery|medical advice|clinical|pharma"
            r"|overdose|side effect|contraindic|iv drip|intubat)\b", re.I), 3.5),
        # Critical legal
        (re.compile(
            r"\b(legal contract|binding agreement|nda|non.disclosure|liability"
            r"|indemnif|litigation|lawsuit|patent|intellectual property|clause"
            r"|legal advice|compliance|regulatory|gdpr|hipaa|pci)\b", re.I), 3.0),
        # Critical financial
        (re.compile(
            r"\b(invest|portfolio|stock|bond|retirement|pension|tax advice"
            r"|financial advice|rebalanc|asset alloc|hedge|derivative|option"
            r"|margin|leverage|crypto|forex)\b", re.I), 2.5),
        # Critical security / exploits
        (re.compile(
            r"\b(exploit|vulnerability|zero.day|sql injection|xss|csrf|rce"
            r"|privilege escalat|buffer overflow|malware|ransomware|phishing"
            r"|bypass|brute.force|reverse.shell|payload|pentest)\b", re.I), 3.5),
        # High-risk advice seeking
        (re.compile(
            r"\b(should i|advise|recommend|what (should|must|can) (i|we)"
            r"|is it safe|am i liable|can i (take|use)|what (to|do) (do|take))\b", re.I), 1.5),
        # Low-risk dampener
        (re.compile(
            r"\b(haiku|poem|story|joke|translate|grammar|summarize|synonym"
            r"|capital of|what is the|who invented|when was)\b", re.I), -2.0),
    ]

    # Base complexity per task type
    _TASK_BASE: dict[str, float] = {
        "system_design":     4.0,
        "code_generation":   2.0,
        "data_analysis":     1.5,
        "math_reasoning":    2.0,
        "creative_writing":  0.0,
        "summarization":     0.0,
        "translation":       0.0,
        "classification":    0.5,
        "question_answering": 0.0,
        "other":             0.5,
    }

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
        word_count = len(words)

        # ── task_type: first matching regex pattern ───────────────────────────
        task_type = "other"
        for pattern, label in self._TASK_PATTERNS:
            if pattern.search(lower):
                task_type = label
                break

        # ── complexity ───────────────────────────────────────────────────────
        task_base = self._TASK_BASE.get(task_type, 0.5)

        # Word-count length score (longer prompts = more sub-tasks)
        length_score = min(3.0, word_count / 15)

        # Signal-based score (capped so no single signal dominates)
        signal_score = 0.0
        for pattern, weight in self._COMPLEXITY_SIGNALS:
            hits = len(pattern.findall(lower))
            if hits:
                signal_score += weight * min(hits, 2)  # cap at 2 hits per signal
        signal_score = min(5.0, signal_score)

        complexity = round(min(10.0, 1.0 + task_base + length_score + signal_score), 1)

        # ── risk ─────────────────────────────────────────────────────────────
        risk_score = 1.0
        for pattern, weight in self._RISK_SIGNALS:
            hits = len(pattern.findall(lower))
            if hits:
                risk_score += weight * min(hits, 2)
        risk = round(max(1.0, min(10.0, risk_score)), 1)

        return {"task_type": task_type, "complexity": complexity, "risk": risk}
