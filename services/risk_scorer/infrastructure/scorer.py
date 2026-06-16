from services.risk_scorer.domain.entities import RiskScore
from services.risk_scorer.domain.interfaces import IRiskScorer

RISK_DOMAINS: dict[str, float] = {
    # High risk (7-10)
    "medical": 9.0, "healthcare": 9.0, "pharmaceutical": 8.5,
    "legal": 9.0, "law": 8.5,
    "finance": 8.0, "financial": 8.0, "investment": 8.5, "trading": 8.0,
    "security": 8.0, "cybersecurity": 8.5, "hacking": 9.0,
    # Medium risk (4-6)
    "code": 5.0, "software": 5.0, "engineering": 5.0,
    "business": 5.5, "hr": 5.0, "hiring": 5.0,
    "data": 4.5, "analytics": 4.5,
    # Low risk (1-3)
    "general": 1.5, "education": 2.0, "writing": 2.0,
    "translation": 1.5, "summarization": 1.5,
}

HIGH_RISK_KEYWORDS: dict[str, float] = {
    "diagnos": 2.5, "treatment": 2.0, "medication": 2.0, "prescription": 2.5,
    "symptom": 2.0, "surgery": 2.5, "dosage": 2.5,
    "lawsuit": 2.5, "liability": 2.0, "contract": 1.5, "legal advice": 2.5,
    "invest": 1.5, "portfolio": 1.5, "stock": 1.5, "financial advice": 2.5,
    "exploit": 2.5, "vulnerability": 2.0, "malware": 2.5, "hack": 2.0,
    "password": 1.5, "credential": 1.5, "bypass": 2.0,
}

LOW_RISK_KEYWORDS: list[str] = [
    "summarize", "translate", "grammar", "spell check", "rephrase",
    "synonym", "antonym", "joke", "poem", "story",
]


class KeywordRiskScorer(IRiskScorer):
    """
    Keyword + domain-based risk scorer.
    Identifies high-risk content patterns and computes a 1-10 risk score.
    """

    async def score(self, prompt: str, domain: str = "general") -> RiskScore:
        lower = prompt.lower()
        triggered_domains: list[str] = []
        base_score = 1.0

        # Domain base score
        domain_score = RISK_DOMAINS.get(domain.lower(), 1.5)
        if domain_score > 3.0:
            triggered_domains.append(domain)

        # Keyword scanning
        keyword_boost = 0.0
        found_keywords: list[str] = []
        for kw, weight in HIGH_RISK_KEYWORDS.items():
            if kw in lower:
                keyword_boost += weight
                found_keywords.append(kw)

        # Low-risk dampening
        low_risk_hits = sum(1 for kw in LOW_RISK_KEYWORDS if kw in lower)
        dampening = low_risk_hits * 0.5

        # Instruction-type boost (advice-seeking)
        advice_boost = 0.0
        if any(w in lower for w in ["advise", "recommend", "should i", "is it safe", "what to do"]):
            advice_boost = 1.0

        final_score = base_score + domain_score + keyword_boost + advice_boost - dampening

        signals = {
            "domain_base": domain_score,
            "keyword_boost": round(keyword_boost, 2),
            "advice_boost": advice_boost,
            "dampening": dampening,
            "found_keywords": found_keywords,
        }

        return RiskScore.from_raw(final_score, triggered_domains, signals)
