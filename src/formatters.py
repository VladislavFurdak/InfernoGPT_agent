"""Shared formatters for ``FinalAnswer`` — used by both the CLI and the
REST API so a single research run produces the same Markdown report
regardless of the caller.

The JSON form (``FinalAnswer.model_dump()``) remains the canonical internal
representation; this module is strictly a presentation layer.
"""

from __future__ import annotations

import re

from src.llm.response_parser import FinalAnswer

# Inline evidence-id references the LLM sometimes embeds in prose despite
# the finalize prompt forbidding them. Covers both bracket styles and the
# optional ``evidence:`` / ``ev`` prefix.
# Matches:
#   ``[ev_abc123]``                  ``(ev_abc123)``
#   ``[ev_aaa; ev_bbb]``             ``(ev_aaa, ev_bbb)``
#   ``[evidence: ev_abc123]``        ``(evidence: ev_abc123)``
#   ``[evidence ev_abc123]``         ``(evidence ev_abc123)``
_EV_INLINE_RE = re.compile(
    r"\s*(?:"
    r"\[\s*(?:evidence\s*:?\s*)?ev_[a-f0-9]+(?:\s*[;,]\s*ev_[a-f0-9]+)*\s*\]"
    r"|\(\s*(?:evidence\s*:?\s*)?ev_[a-f0-9]+(?:\s*[;,]\s*ev_[a-f0-9]+)*\s*\)"
    r")",
    re.IGNORECASE,
)


def strip_evidence_ids(text: str | None) -> str:
    """Remove inline ``[ev_xxx]`` citations that sometimes slip through
    despite the finalize prompt forbidding them.

    Provenance still lives in ``FinalClaim.evidence_ids``; this only cleans
    up the prose for human consumption.
    """
    if not text:
        return ""
    cleaned = _EV_INLINE_RE.sub("", text)
    # Collapse leftover artifacts: double spaces, space-before-punctuation.
    cleaned = re.sub(r" +([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"  +", " ", cleaned)
    return cleaned.strip()


def format_answer_markdown(
    answer: FinalAnswer,
    run_id: str,
    elapsed_seconds: float,
) -> str:
    """Render ``FinalAnswer`` as a GitHub-Flavored Markdown research report.

    Layout:
        # Research Result
        <answer_text from the LLM — already Markdown>
        ## Key Findings  (numbered list of statements, no type/confidence labels)
        ## Overall Reliability: NN%
        ## Caveats       (bulleted)
        ---
        _Run: `abcdef12` · Time: 12.3s_
    """
    parts: list[str] = ["# Research Result", ""]

    body = strip_evidence_ids(answer.answer_text)
    if body:
        parts.append(body)
        parts.append("")

    if answer.claims:
        parts.append("## Key Findings")
        parts.append("")
        for i, claim in enumerate(answer.claims, 1):
            statement = strip_evidence_ids(claim.statement)
            parts.append(f"{i}. {statement}")
        parts.append("")

    parts.append(f"## Overall Reliability: {answer.overall_confidence:.0%}")
    parts.append("")

    caveats = [
        strip_evidence_ids(c) for c in (answer.caveats or [])
        if c and "Parse error" not in c
    ]
    if caveats:
        parts.append("## Caveats")
        parts.append("")
        for cav in caveats:
            parts.append(f"- {cav}")
        parts.append("")

    parts.append("---")
    parts.append(f"_Run: `{run_id[:8]}` · Time: {elapsed_seconds:.1f}s_")

    return "\n".join(parts).rstrip() + "\n"
