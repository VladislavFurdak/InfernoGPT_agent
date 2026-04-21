"""LLM-based claim extraction — replaces blind text chunking for evidence.

Contract
========

Input:
    - ``query``  : the research question driving the run
    - ``url``    : source URL (for provenance + LLM context)
    - ``title``  : page title
    - ``text``   : cleaned page body (can be long; we pass up to
      ``MAX_TEXT_FOR_EXTRACTION`` chars to bound prompt cost)

Output:
    ``list[ExtractedClaim]`` — zero or more claims, each a technical
    fact-shaped sentence verbatim-grounded in the source. The caller
    turns each claim into an ``EvidenceCreate``.

Why a prompt instead of chunking:
    - ``runner._chunk_text(text, max_chunk=500)[:3]`` gave us blind first-500
      char chunks — for an RFC or academic page this is the boilerplate
      intro, not the load-bearing specifics.
    - A prompt can instead scan the full (truncated) page for the sentences
      that actually answer the research question, and surface verbatim
      quotes with 1-line context — much denser per chunk of evidence.

Crash-safety:
    On any LLM error / parse failure returns ``[]``. Caller is expected to
    fall back to chunked snippets in that case.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.logging_.logger import get_logger

if TYPE_CHECKING:
    from src.llm.client import LLMClient

logger = get_logger(__name__)

# Keep extraction prompts bounded. 8 KB of clean text is enough for the
# densest technical claims on a single page; anything larger should be
# summarised first or paginated by the fetcher.
MAX_TEXT_FOR_EXTRACTION = 8000

# At most this many claims per page — denser than chunk-based saving.
MAX_CLAIMS_PER_PAGE = 8


@dataclass(slots=True, frozen=True)
class ExtractedClaim:
    """A single query-relevant claim extracted from a source."""

    claim: str          # Self-contained sentence, <= 400 chars
    quote: str          # Verbatim span from the source that grounds the claim
    relevance: float    # LLM self-rated 0..1, used to weight confidence


CLAIM_EXTRACTOR_SYSTEM_PROMPT = """You extract query-relevant technical claims from a single web page for a research agent.

GOAL
Given a research QUERY and the cleaned text of one web page, return the most information-dense claims that directly answer the query. Prefer SPECIFIC technical content (protocol details, numeric facts, spec references, concrete removed/added behaviors) over generic marketing summaries ("faster and safer").

RULES
1. Return 0-8 claims. Zero is valid — if the page does not address the query, return an empty list.
2. Each "claim" is a self-contained declarative sentence (no pronouns referring to context outside itself). Max 400 characters.
3. Each "quote" is a VERBATIM span copied from the page text that grounds the claim. Typical length 20-300 characters for prose. Up to 600 characters if the verbatim span is a code example (see rule 8). No paraphrasing in the quote field.
4. "relevance" is your self-assessed 0..1 score for how directly the claim answers the QUERY. Be honest: tangential claims get <0.4, core specifics get >0.7.
5. PREFER: numbers, RFC section references, named algorithms / ciphers, removed/added features, concrete API changes, version differences.
6. AVOID: marketing taglines, generic security platitudes, vendor promotional text, tutorial introductions, "in this article we will discuss...".
7. DEDUPLICATE: if two paragraphs say the same thing, extract it once.
8. CODE CAPTURE — if the QUERY is about programming, a library, an API, a language feature, or any topic where a code example carries information that prose cannot, and the page contains a minimal illustrative code snippet (function signature + 1-8 lines of usage, a class declaration with its members, a config block, a CLI invocation), INCLUDE that snippet VERBATIM in the "quote" field of a separate claim. The "claim" field then describes what the snippet demonstrates in one sentence. Preserve whitespace, newlines, and syntax characters exactly. Prefer the shortest self-contained example over a long one.

OUTPUT FORMAT — STRICT JSON, no prose, no markdown fences:
{
  "claims": [
    {"claim": "<self-contained sentence>", "quote": "<verbatim span>", "relevance": <float>},
    ...
  ]
}

EXAMPLE

QUERY: "What's new in TLS 1.3?"

PAGE TEXT (excerpt):
"TLS 1.3 removes support for static RSA and static DH key exchange; only (EC)DHE with forward secrecy remains. The handshake is reduced from two round-trips to one; after ServerHello all subsequent records are encrypted under traffic keys derived by HKDF. Legacy features including renegotiation, compression, and the DSA signature algorithm have been removed. 0-RTT data (early_data) is permitted but is vulnerable to replay attacks unless applications are idempotent."

EXPECTED OUTPUT:
{
  "claims": [
    {"claim": "TLS 1.3 removes static RSA and static DH key exchange, leaving only (EC)DHE variants that provide forward secrecy.", "quote": "TLS 1.3 removes support for static RSA and static DH key exchange; only (EC)DHE with forward secrecy remains.", "relevance": 0.95},
    {"claim": "The TLS 1.3 handshake completes in one round-trip instead of two, and every record after ServerHello is encrypted under HKDF-derived traffic keys.", "quote": "The handshake is reduced from two round-trips to one; after ServerHello all subsequent records are encrypted under traffic keys derived by HKDF.", "relevance": 0.9},
    {"claim": "TLS 1.3 removes legacy features including renegotiation, TLS-level compression, and the DSA signature algorithm.", "quote": "Legacy features including renegotiation, compression, and the DSA signature algorithm have been removed.", "relevance": 0.85},
    {"claim": "TLS 1.3 0-RTT (early_data) is permitted but is vulnerable to replay attacks unless the application's handling is idempotent.", "quote": "0-RTT data (early_data) is permitted but is vulnerable to replay attacks unless applications are idempotent.", "relevance": 0.9}
  ]
}
"""


CLAIM_EXTRACTOR_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim":     {"type": "string"},
                    "quote":     {"type": "string"},
                    "relevance": {"type": "number"},
                },
                "required": ["claim", "quote", "relevance"],
            },
        },
    },
    "required": ["claims"],
}


async def extract_claims(
    query: str,
    url: str,
    title: str,
    text: str,
    llm: LLMClient,
) -> list[ExtractedClaim]:
    """Extract query-relevant claims from a fetched page. Returns ``[]`` on failure."""
    query = (query or "").strip()
    text  = (text  or "").strip()
    if not query or len(text) < 100:
        return []

    truncated = text[:MAX_TEXT_FOR_EXTRACTION]

    user_content = (
        f"QUERY: {query}\n\n"
        f"SOURCE URL: {url}\n"
        f"SOURCE TITLE: {title}\n\n"
        f"PAGE TEXT:\n{truncated}"
    )

    messages = [
        {"role": "system", "content": CLAIM_EXTRACTOR_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]

    try:
        raw = await llm.step(messages, schema=CLAIM_EXTRACTOR_SCHEMA, temperature=0.0)
        data = json.loads(raw)
        raw_claims = data.get("claims", []) or []
        out: list[ExtractedClaim] = []
        for c in raw_claims[:MAX_CLAIMS_PER_PAGE]:
            claim = (c.get("claim") or "").strip()
            quote = (c.get("quote") or "").strip()
            try:
                relevance = float(c.get("relevance", 0.5))
            except (TypeError, ValueError):
                relevance = 0.5
            if not claim or not quote:
                continue
            out.append(ExtractedClaim(
                claim=claim[:400],
                quote=quote[:400],
                relevance=max(0.0, min(1.0, relevance)),
            ))
        logger.info(
            "claims_extracted",
            url=url[:80],
            count=len(out),
            avg_relevance=(sum(c.relevance for c in out) / len(out)) if out else 0.0,
        )
        return out
    except Exception as exc:
        logger.warning("claim_extractor_failed", url=url[:80], error=str(exc))
        return []
