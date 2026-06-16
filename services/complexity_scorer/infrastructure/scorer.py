import re
from services.complexity_scorer.domain.entities import ComplexityScore
from services.complexity_scorer.domain.interfaces import IComplexityScorer

TECHNICAL_TERMS = {
    "algorithm", "architecture", "microservice", "distributed", "kubernetes",
    "neural network", "machine learning", "deep learning", "gradient", "recursion",
    "concurrent", "asynchronous", "scalability", "optimization", "encryption",
    "blockchain", "api", "database", "query", "schema", "deploy", "container",
    "orchestration", "sharding", "replication", "consensus", "load balancer",
    "caching", "indexing", "normalization", "transaction", "idempotent",
}

MULTI_STEP_PATTERNS = [
    r"\bstep\s+\d+\b", r"\bfirst[,\s]", r"\bsecond[,\s]", r"\bthird[,\s]",
    r"\bthen\b", r"\bafter\b", r"\bfinally\b", r"\bmoreover\b",
    r"\band also\b", r"\bin addition\b",
]

DOMAIN_COMPLEXITY_BOOST = {
    "medical": 1.5, "legal": 1.5, "finance": 1.2,
    "security": 1.3, "software": 1.0, "general": 0.0,
}


class HeuristicComplexityScorer(IComplexityScorer):
    """
    Rule-based complexity scorer using linguistic and semantic signals.
    No external API calls — fully deterministic and fast.
    """

    async def score(self, prompt: str, domain: str = "general") -> ComplexityScore:
        lower = prompt.lower()
        words = lower.split()
        sentences = re.split(r"[.!?]", prompt)
        sentences = [s for s in sentences if s.strip()]

        # Signal 1: prompt length (normalized to 0-2)
        length_score = min(2.0, len(words) / 50)

        # Signal 2: technical term density (0-3)
        tech_count = sum(1 for term in TECHNICAL_TERMS if term in lower)
        tech_score = min(3.0, tech_count * 0.6)

        # Signal 3: sentence complexity (avg words per sentence, 0-2)
        avg_sent_len = len(words) / max(1, len(sentences))
        sentence_score = min(2.0, avg_sent_len / 15)

        # Signal 4: multi-step reasoning indicators (0-2)
        step_hits = sum(1 for p in MULTI_STEP_PATTERNS if re.search(p, lower))
        step_score = min(2.0, step_hits * 0.5)

        # Signal 5: question marks / nested questions (0-1)
        question_score = min(1.0, prompt.count("?") * 0.3)

        raw = 1.0 + length_score + tech_score + sentence_score + step_score + question_score
        boost = DOMAIN_COMPLEXITY_BOOST.get(domain, 0.0)
        raw += boost

        signals = {
            "length_score": round(length_score, 2),
            "tech_term_score": round(tech_score, 2),
            "sentence_score": round(sentence_score, 2),
            "multi_step_score": round(step_score, 2),
            "question_score": round(question_score, 2),
            "domain_boost": boost,
            "word_count": len(words),
            "tech_terms_found": tech_count,
        }

        return ComplexityScore.from_raw(raw, signals)
