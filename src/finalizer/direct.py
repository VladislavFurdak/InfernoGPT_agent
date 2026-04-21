"""Direct-answer finalization for simple queries.

Used when QueryIntent is FACT, DECISION, or CLARIFY.
Generates a concise, focused answer without sectional decomposition.
Follows the invariants:
  - First sentence = direct answer
  - Every fact is verifiable (number, name, link)
  - Sources inline, not footnotes
  - Ends with a next-step suggestion
  - Length matches query complexity (300-1500 chars)
"""

from __future__ import annotations

from config.settings import settings
from src.evidence_store.schemas import EvidenceItem
from src.llm.client import LLMClient
from src.llm.response_parser import FinalAnswer, FinalClaim, extract_json
from src.llm.schemas import FINAL_ANSWER_SCHEMA
from src.logging_.logger import get_logger

logger = get_logger(__name__)


def _build_fact_prompt(query: str, evidence_text: str) -> str:
    """Prompt for FACT intent: concise answer in Markdown, no inline citations."""
    return (
        f"Answer this question as a short, well-structured research note.\n\n"
        f"Query: {query}\n\n"
        f"{evidence_text}\n\n"
        f"FORMAT REQUIREMENTS (strict):\n"
        f"- Write ``answer_text`` as valid GitHub-Flavored Markdown.\n"
        f"- Start with a level-2 heading ``## Summary`` giving the direct answer in 2–4 sentences.\n"
        f"- If the topic has multiple facets, add further ``##`` sections "
        f"(e.g. ``## Key changes``, ``## Why it matters``, ``## Caveats``).\n"
        f"- LIST over prose: whenever the content is an enumeration — a set of items, features, "
        f"differences, steps, options, removed/added things — render it as a Markdown bullet "
        f"(``-``) or numbered list, one bullet per item. Do NOT smash enumerated items into a "
        f"comma-separated prose paragraph. Use ``**bold**`` for terms inside items.\n"
        f"- Use specific facts from the evidence (names, numbers, dates). No vague filler.\n"
        f"- NUMERIC CLAIMS: any specific quantitative figure (percentages, multipliers like '10x', "
        f"benchmark numbers, memory/latency overhead ratios) MUST come from a primary source "
        f"(vendor docs, RFC, spec, peer-reviewed paper) OR be corroborated by at least two "
        f"independent non-primary sources. If only one third-party blog is the grounding, OMIT "
        f"the figure — state the qualitative fact without the number rather than publishing a "
        f"dubious benchmark as universal.\n"
        f"- End with a ``## Sources`` section listing 5–8 of the most relevant references "
        f"as a bulleted list of **Markdown links** in the form ``- [Title](URL)``. "
        f"Use the clean page title, not the URL or the evidence id. "
        f"Order sources from most authoritative/primary (e.g. the RFC, the spec, the vendor's "
        f"official docs) to supplementary (blogs, explainers).\n\n"
        f"CITATION RULES (strict):\n"
        f"- DO NOT write evidence IDs in ``answer_text`` in ANY form. Forbidden examples: "
        f"``[ev_abc]``, ``[ev_aaa; ev_bbb]``, ``(ev_abc)``, ``(evidence: ev_abc)``, "
        f"``[evidence ev_abc]``, bare ``ev_abc123``. Brackets, parentheses, or the "
        f"word 'evidence' with a colon are all forbidden. The reader will not see them.\n"
        f"- Attribute sources by name inline (e.g. ``according to Cloudflare``, "
        f"``per RFC 8446``), not by ID.\n"
        f"- The ``claims`` array still carries evidence_ids for provenance — put IDs there, "
        f"never in the prose.\n\n"
        f"Return ONLY valid JSON with keys: answer_text, claims, overall_confidence, caveats."
    )


def _build_decision_prompt(query: str, evidence_text: str) -> str:
    """Prompt for DECISION intent: ranked options with concrete details."""
    return (
        f"Help the user make a decision based on the evidence.\n\n"
        f"Query: {query}\n\n"
        f"{evidence_text}\n\n"
        f"RULES:\n"
        f"- Start with a brief framing sentence acknowledging what 'best' depends on.\n"
        f"- List 3-7 concrete options, ranked by quality/relevance.\n"
        f"- For each option include: name, specific rating/price/address if available, "
        f"one sentence explaining why it's good, and the source of the information.\n"
        f"- Cite sources INLINE: 'TheFork shows 9.5/10' not '[3]'.\n"
        f"- After the list, give a simple 1-2-3 ranking summary.\n"
        f"- End by offering to narrow the search (e.g., 'I can filter by budget, style, or location').\n"
        f"- Keep answer_text between 800-2000 characters.\n"
        f"- Do NOT use ## headers. Use **bold** for option names.\n"
        f"- Do NOT write evidence IDs in answer_text in ANY form — not ``[ev_xxx]``, "
        f"``(ev_xxx)``, ``(evidence: ev_xxx)``, ``[evidence ev_xxx]``, nor bare ``ev_xxx``. "
        f"Attribute by source name instead (e.g. 'per RFC 8446', 'according to Microsoft Learn'). "
        f"Evidence IDs live in the ``claims`` array, never in prose.\n\n"
        f"Return ONLY valid JSON with keys: answer_text, claims, overall_confidence, caveats."
    )


def _build_clarify_prompt(query: str, evidence_text: str) -> str:
    """Prompt for CLARIFY intent: explain ambiguity, offer interpretations."""
    return (
        f"The user's query seems ambiguous or contradictory. Help them clarify.\n\n"
        f"Query: {query}\n\n"
        f"{evidence_text}\n\n"
        f"RULES:\n"
        f"- Start by briefly explaining what seems unclear or contradictory.\n"
        f"- Offer 2-4 possible interpretations of what the user might mean, "
        f"rendered as a Markdown bullet list (``-``), one bullet per interpretation. "
        f"Enumerations belong in a list, not a prose paragraph.\n"
        f"- For the most likely interpretation, give a brief helpful answer.\n"
        f"- End by asking the user to clarify which interpretation they meant.\n"
        f"- Keep answer_text between 400-1000 characters.\n"
        f"- Be helpful, not condescending.\n"
        f"- Do NOT write evidence IDs in answer_text in ANY form — not ``[ev_xxx]``, "
        f"``(ev_xxx)``, ``(evidence: ev_xxx)``, ``[evidence ev_xxx]``, nor bare ``ev_xxx``. "
        f"Attribute by source name instead (e.g. 'per RFC 8446', 'according to Microsoft Learn'). "
        f"Evidence IDs live in the ``claims`` array, never in prose.\n\n"
        f"Return ONLY valid JSON with keys: answer_text, claims, overall_confidence, caveats."
    )


# Map intent to prompt builder
_INTENT_PROMPTS = {
    "fact": _build_fact_prompt,
    "decision": _build_decision_prompt,
    "clarify": _build_clarify_prompt,
}


async def direct_finalize(
    llm: LLMClient,
    query: str,
    evidence_text: str,
    intent: str,
    num_ctx: int,
    finalize_timeout: int,
) -> FinalAnswer:
    """Generate a direct answer for simple intents (FACT, DECISION, CLARIFY).

    No sectional decomposition, no outline, no per-section critic.
    Single LLM call with intent-specific prompt.
    """
    prompt_builder = _INTENT_PROMPTS.get(intent, _build_fact_prompt)
    prompt = prompt_builder(query, evidence_text)

    logger.info("direct_finalize_start", intent=intent, query=query[:80])

    raw = await llm.generate(
        prompt,
        temperature=0.3,
        max_tokens=4096,
        num_ctx=num_ctx,
        repeat_penalty=1.05,
        json_format=FINAL_ANSWER_SCHEMA,
        timeout_override=finalize_timeout,
    )

    try:
        data = extract_json(raw)
        answer_text = data.get("answer_text", "")
        claims_data = data.get("claims", [])
        claims = [
            FinalClaim(
                statement=c.get("statement", ""),
                evidence_ids=c.get("evidence_ids", []),
                claim_type=c.get("claim_type", "UNKNOWN").upper(),
                confidence=c.get("confidence", 0.5),
            )
            for c in claims_data
        ]
        overall_confidence = data.get("overall_confidence", 0.5)
        caveats = data.get("caveats", [])
    except Exception as e:
        logger.warning("direct_finalize_parse_failed", error=str(e))
        # Fallback: use raw text as answer
        answer_text = raw.strip()
        claims = []
        overall_confidence = 0.3
        caveats = [f"Parse failed: {e}"]

    logger.info(
        "direct_finalize_done",
        intent=intent,
        chars=len(answer_text),
        claims=len(claims),
    )

    return FinalAnswer(
        answer_text=answer_text,
        claims=claims,
        overall_confidence=overall_confidence,
        caveats=caveats,
    )
