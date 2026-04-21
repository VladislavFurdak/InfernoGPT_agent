"""Shared utilities and schemas used by multiple finalization strategies."""

from __future__ import annotations

import re

from src.llm.response_parser import ClaimType, FinalAnswer
from src.logging_.logger import get_logger

logger = get_logger(__name__)


# Schema for claims-only extraction (used by sectional and two-phase)
CLAIMS_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "statement": {"type": "string"},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                    "claim_type": {
                        "type": "string",
                        "enum": ["OBSERVED", "INFERRED", "ESTIMATED", "UNKNOWN"],
                    },
                    "confidence": {"type": "number"},
                },
                "required": ["statement", "claim_type", "confidence"],
            },
        },
        "overall_confidence": {"type": "number"},
        "caveats": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["claims", "overall_confidence", "caveats"],
}


def build_general_prompt(query: str, evidence_text: str) -> str:
    """Build finalize prompt for general (non-technical) queries."""
    return (
        f"You are a research agent writing a comprehensive, detailed report.\n"
        f"You MUST return ONLY valid JSON. No other text.\n\n"
        f"Query: {query}\n\n"
        f"{evidence_text}\n\n"
        f"WRITING RULES:\n"
        f"1. answer_text MUST be at least 3000 characters.\n"
        f"2. FIRST SENTENCE must directly answer the query. No generic introductions.\n"
        f"3. Start simple (beginner-friendly), then add depth progressively.\n"
        f"4. Cite sources INLINE: 'NIST states that...' or 'According to Einstein Online, ...'\n"
        f"   Do NOT use [3] or [4] style references.\n"
        f"5. Every fact must be specific and verifiable (names, numbers, dates).\n"
        f"6. Use ## for sections, **bold** for key terms, bullet lists, tables where helpful.\n"
        f"7. Include concrete examples and analogies to explain complex ideas.\n"
        f"8. LAST PARAGRAPH must suggest what the reader could explore next.\n"
        f"9. Reference evidence by ID in claims only (not in answer_text).\n"
        f"10. Include at least 5 claims with evidence references.\n\n"
        f"Return ONLY valid JSON with keys: answer_text, claims, overall_confidence, caveats."
    )


def build_technical_prompt(query: str, evidence_text: str) -> str:
    """Build finalize prompt for technical/scientific queries."""
    return (
        f"You are a technical research agent writing an in-depth engineering/scientific report.\n"
        f"You MUST return ONLY valid JSON. No other text.\n\n"
        f"Query: {query}\n\n"
        f"{evidence_text}\n\n"
        f"WRITING RULES FOR TECHNICAL REPORT:\n"
        f"1. answer_text MUST be at least 4000 characters.\n"
        f"2. FIRST SENTENCE must directly address the query. No generic intro.\n"
        f"3. Start with a simple beginner explanation, THEN add formulas and technical depth.\n"
        f"4. MANDATORY formulas: show formula → explain each variable → substitute numbers → result with units.\n"
        f"   Example: '$\\gamma = 1/\\sqrt{{1-v^2/c^2}}$, at $v=0.8c$: $\\gamma \\approx 1.67$'\n"
        f"5. Cite sources INLINE: 'OpenStax states that...' not '[3]'.\n"
        f"6. Include concrete analogies to explain each complex concept.\n"
        f"7. Use ## sections, **bold**, tables, code blocks where helpful.\n"
        f"8. Every section: specific facts (names, dates, measurements), not vague prose.\n"
        f"9. LAST PARAGRAPH: suggest next steps for the reader.\n"
        f"10. Reference evidence by ID in claims only (not in answer_text).\n"
        f"11. Include at least 7 claims with evidence references.\n\n"
        f"Return ONLY valid JSON with keys: answer_text, claims, overall_confidence, caveats."
    )


def build_url_index(evidence_text: str) -> str:
    """Extract unique URLs from evidence text and format as a reference list."""
    urls = re.findall(r'https?://[^\s)]+', evidence_text)
    seen: set[str] = set()
    unique_urls: list[str] = []
    for url in urls:
        url = url.rstrip(".,;:")
        domain_match = re.search(r'https?://(?:www\.)?([^/]+)', url)
        domain = domain_match.group(1) if domain_match else url
        if domain not in seen:
            seen.add(domain)
            unique_urls.append(f"  - [{domain}]({url})")
    return "\n".join(unique_urls[:15])


# ---------------------------------------------------------------------------
# LaTeX delimiter fixer — LLMs often output ( ... ) instead of \( ... \)
# ---------------------------------------------------------------------------

_LATEX_CMD = re.compile(r"\\(?:text|frac|sqrt|times|cdot|div|sum|prod|int|lim|"
                        r"infty|alpha|beta|gamma|delta|epsilon|theta|lambda|mu|"
                        r"pi|sigma|omega|partial|nabla|approx|neq|leq|geq|"
                        r"mathrm|mathbf|hat|bar|vec|dot|ddot|tilde|overline|"
                        r"left|right|begin|end|quad|qquad|,|;|!)")

_MATH_INDICATORS = re.compile(r"\\[a-zA-Z]+|[_^]\{|\$")


def fix_latex_delimiters(text: str) -> str:
    r"""Fix common LLM LaTeX mistake: bare delimiters → escaped delimiters.

    ``( m = 1 \, \text{kg} )``  →  ``\( m = 1 \, \text{kg} \)``
    ``[ E = 9.00 \times 10^{16} ]``  →  ``\[ E = 9.00 \times 10^{16} \]``

    Only fixes when content looks like LaTeX (contains ``\command`` or ``^{``/``_{``).
    Normal text like ``(see figure 1)`` is left unchanged.
    """
    def _fix_inline(m: re.Match) -> str:
        content = m.group(1)
        if _MATH_INDICATORS.search(content):
            return f"\\({content}\\)"
        return m.group(0)

    def _fix_display(m: re.Match) -> str:
        content = m.group(1)
        if _MATH_INDICATORS.search(content):
            return f"\\[{content}\\]"
        return m.group(0)

    # Fix inline: ( latex ) → \( latex \)  (not already prefixed with \)
    text = re.sub(r"(?<!\\)\(([^()]*?\\[a-zA-Z,;!][^()]*?)\)", _fix_inline, text)

    # Fix display: [ latex ] → \[ latex \]  (not already prefixed with \)
    text = re.sub(r"(?<!\\)\[([^\[\]]*?\\[a-zA-Z,;!][^\[\]]*?)\]", _fix_display, text)

    # Also fix ^{ and _{ patterns without \commands (e.g. "( x^{2} + y^{2} )")
    text = re.sub(
        r"(?<!\\)\(([^()]*?[_^]\{[^()]*?)\)",
        _fix_inline, text,
    )
    text = re.sub(
        r"(?<!\\)\[([^\[\]]*?[_^]\{[^\[\]]*?)\]",
        _fix_display, text,
    )

    return text


def enforce_evidence_gating(answer: FinalAnswer, valid_evidence_ids: set[str]) -> FinalAnswer:
    """Programmatic validation: enforce evidence gating rules.

    - OBSERVED claims without evidence IDs -> downgrade to UNKNOWN
    - Phantom evidence references -> remove
    """
    for claim in answer.claims:
        claim.evidence_ids = [
            eid for eid in claim.evidence_ids if eid in valid_evidence_ids
        ]
        if claim.claim_type == ClaimType.OBSERVED and not claim.evidence_ids:
            logger.warning(
                "gating_downgrade",
                claim=claim.statement[:80],
                reason="OBSERVED claim has no valid evidence IDs",
            )
            claim.claim_type = ClaimType.UNKNOWN
            claim.confidence = min(claim.confidence, 0.3)

    return answer
