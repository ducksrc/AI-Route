"""
Prompt Preprocessor
===================
Cleans raw user input before MiniLM embedding.

Pipeline:
    1. Normalize whitespace and newlines
    2. Remove emojis and non-ASCII symbols
    3. Expand contractions  (can't → cannot)
    4. Spell correction     (recieve → receive)
    5. Lowercase
    6. Final whitespace cleanup

The ORIGINAL prompt is still sent to the LLM for response generation.
Only the CLEANED prompt is used for routing analysis.
"""

import re

try:
    import contractions as _contractions_lib
    _HAS_CONTRACTIONS = True
except ImportError:
    _HAS_CONTRACTIONS = False

try:
    from autocorrect import Speller as _Speller
    _spell_checker = _Speller(lang="en")
    _HAS_AUTOCORRECT = True
except ImportError:
    _HAS_AUTOCORRECT = False

# Keep: word chars, spaces, common punctuation
_KEEP = re.compile(r"[^\w\s\.\?\!\,\-\:\;\'\"/]")
_WHITESPACE = re.compile(r"\s+")

# Technical terms that autocorrect tends to mangle — skip correction for these
_TECH_SAFE = re.compile(
    r"\b(api|sql|http|https|jwt|oauth|rest|grpc|cdn|aws|gcp|k8s|"
    r"docker|redis|kafka|nginx|fastapi|react|vue|node|typescript|"
    r"postgresql|mongodb|kubernetes|microservice|async|await|"
    r"yaml|json|csv|xml|html|css|bash|linux|macos|windows)\b",
    re.IGNORECASE,
)


def _expand_contractions(text: str) -> str:
    if not _HAS_CONTRACTIONS:
        # Manual fallback for most common contractions
        manual = {
            "can't": "cannot", "won't": "will not", "don't": "do not",
            "doesn't": "does not", "didn't": "did not", "isn't": "is not",
            "aren't": "are not", "wasn't": "was not", "weren't": "were not",
            "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
            "i'm": "i am", "i've": "i have", "i'll": "i will", "i'd": "i would",
            "you're": "you are", "you've": "you have", "you'll": "you will",
            "he's": "he is", "she's": "she is", "it's": "it is",
            "we're": "we are", "they're": "they are", "that's": "that is",
            "there's": "there is", "what's": "what is", "who's": "who is",
        }
        for k, v in manual.items():
            text = re.sub(r"\b" + re.escape(k) + r"\b", v, text, flags=re.IGNORECASE)
        return text
    return _contractions_lib.fix(text)


def _spell_correct(text: str) -> str:
    if not _HAS_AUTOCORRECT:
        return text

    # Preserve technical terms by replacing them with placeholders
    protected = {}
    counter   = [0]

    def protect(m):
        key = f"__TECH{counter[0]}__"
        protected[key] = m.group(0)
        counter[0] += 1
        return key

    text_safe = _TECH_SAFE.sub(protect, text)
    corrected  = _spell_checker(text_safe)

    # Restore protected terms
    for key, val in protected.items():
        corrected = corrected.replace(key, val)

    return corrected


class PromptPreprocessor:
    """
    Stateless text cleaner.  Thread-safe — create once and reuse.

    Example:
        pp = PromptPreprocessor()
        clean = pp.clean("Desing a distrubted payement systm 🚀")
        # → "design a distributed payment system"
    """

    def clean(self, prompt: str) -> str:
        """
        Full preprocessing pipeline.

        Args:
            prompt: Raw user input, possibly with typos and emojis.

        Returns:
            Cleaned, lowercased string ready for MiniLM embedding.
        """
        if not prompt:
            return ""

        # 1. Normalize whitespace
        text = _WHITESPACE.sub(" ", prompt).strip()

        # 2. Strip emojis and non-ASCII symbols (keep standard punctuation)
        text = _KEEP.sub(" ", text)

        # 3. Expand contractions
        text = _expand_contractions(text)

        # 4. Spell correction (protects tech terms)
        text = _spell_correct(text)

        # 5. Lowercase
        text = text.lower()

        # 6. Final whitespace cleanup
        text = _WHITESPACE.sub(" ", text).strip()

        return text
