"""Transparent, deterministic question-type classifier."""
from __future__ import annotations
import re
from app.config import QUESTION_TYPES

SUMMARY_PATTERNS = (
    r"\bsummar(?:y|ize|ise|izing|ising)\b", r"\boverview\b", r"\bmain (?:ideas|points|findings)\b",
    r"\bkey (?:ideas|points|takeaways)\b", r"\bin brief\b", r"\bwhat is (?:this|the) (?:document|report|text) about\b",
)
MULTI_HOP_PATTERNS = (
    r"\bcompare\b", r"\bcontrast\b", r"\brelationship\b", r"\brelate\b", r"\bconnect(?:ed|s|ing)?\b",
    r"\bacross (?:the )?(?:documents|passages|sections)\b", r"\bcombine\b", r"\bmultiple (?:steps|documents|sources)\b",
    r"\bhow .*\baffect(?:s|ed|ing)?\b", r"\bhow .*\binfluenc(?:e|es|ed|ing)\b", r"\bhow .*\bimpact(?:s|ed|ing)?\b",
    r"\bhow .*\blead(?:s|ing)? to\b", r"\bhow .*\b(?:cause|causes|caused|causing)\b",
    r"\bexplain how\b", r"\btrace how\b", r"\bwhy .*\bresult(?:ed)? in\b", r"\bwhat links\b", r"\binfer\b.*\bfrom\b",
)
EXACT_PATTERNS = (
    r"\bexact(?:ly)?\b", r"\bverbatim\b", r"\bquote\b", r"\bquotation\b", r"\bspecific date\b",
    r"\bwhich (?:date|year|page|section|number|amount|person|company|model)\b", r"\bhow many\b", r"\bhow much\b",
    r"\bwhat (?:date|year|number|amount|percentage|percent|time|page|version|id)\b", r"\bprecisely\b",
    r"\bexact value\b", r"\bname the\b",
)


def classify_question(question: str) -> str:
    """Return one of summary, factual_lookup, exact_detail, or multi_hop.

    The rules are intentionally interpretable. Multi-hop has precedence when a
    question explicitly requires combining or comparing evidence; exact-detail
    takes precedence over a generic summary/factual pattern.
    """
    q = re.sub(r"\s+", " ", (question or "").strip().lower())
    if not q:
        return "factual_lookup"
    if any(re.search(p, q) for p in MULTI_HOP_PATTERNS):
        return "multi_hop"
    if any(re.search(p, q) for p in EXACT_PATTERNS):
        return "exact_detail"
    if any(re.search(p, q) for p in SUMMARY_PATTERNS):
        return "summary"
    return "factual_lookup"


def validate_question_type(value: str) -> str:
    normalized = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {"factual": "factual_lookup", "lookup": "factual_lookup", "exact": "exact_detail", "multihop": "multi_hop"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in QUESTION_TYPES:
        raise ValueError(f"Unknown question_type {value!r}. Expected one of: {', '.join(QUESTION_TYPES)}")
    return normalized
