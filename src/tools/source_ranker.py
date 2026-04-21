"""LLM-based source ranker — replaces domain-suffix heuristics.

Contract
========

Input:
    - ``query``   : the research question
    - ``results`` : list of search-result dicts with at least
      ``url``, ``title``, ``snippet``; may also include ``date``

Output:
    ``dict[url, RankedSource]`` — one entry per input URL. Missing URLs
    are dropped; callers should default any missing URL back to tier_3.

What the prompt asks the model to judge (per URL):
    - ``tier``      : ``T1`` / ``T2`` / ``T3`` / ``T4``
      * T1 — primary / authoritative (RFC, standard, official spec,
        academic paper, major vendor technical docs)
      * T2 — reputable secondary (Wikipedia, quality news, well-known
        engineering blogs like Cloudflare / Google / Microsoft security)
      * T3 — general reputable (medium-quality blogs, tutorials,
        vendor marketing that still carries useful content)
      * T4 — low quality (SEO farms, AI-generated, forum posts without
        citations) — deprioritise or drop
    - ``relevance`` : 0..1 match between source and the query's intent
    - ``reason``    : one-line justification (for logs and transparency)

Why a prompt instead of a domain list:
    Hardcoded lists ("*.gov .edu → T1, wikipedia → T2") cannot see context.
    The RFC editor lives at ``rfc-editor.org`` and ``datatracker.ietf.org``;
    an academic paper lives on ``arxiv.org`` or an institution; a vendor
    engineering blog can be T1 or T4 depending on whether it cites specs.
    Let the model judge authority per-query.

Crash-safety:
    On any failure returns an empty dict — callers proceed with their
    existing default tiering. This module never raises to its caller.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.logging_.logger import get_logger

if TYPE_CHECKING:
    from src.llm.client import LLMClient
    from src.tools.authority_profile import AuthorityProfile

logger = get_logger(__name__)

# How many results we send to the ranker per call. Above ~20 the prompt
# grows and the model's relative judgements degrade — if callers have more
# results they should batch.
MAX_RESULTS_PER_CALL = 20


@dataclass(slots=True, frozen=True)
class RankedSource:
    """Ranker verdict for one search result."""

    url: str
    tier: str        # T1 | T2 | T3 | T4
    relevance: float # 0..1
    reason: str      # short justification


_TIER_TO_LEGACY = {
    "T1": "tier_1",
    "T2": "tier_2",
    "T3": "tier_3",
    "T4": "tier_3",  # map lowest to existing legacy tier_3 — still stored
}


SOURCE_RANKER_SYSTEM_PROMPT = """You rank web search results for a research agent by authority and query-fit.

GOAL
Given a QUERY and a list of search results (each with url, title, snippet, optional date), assign each URL one of four authority tiers and a relevance score. Your output drives: (a) which URLs get deep-fetched, (b) which evidence dominates the final synthesis.

TIER DEFINITIONS (authority for the topic the QUERY is about):
- "T1" PRIMARY / AUTHORITATIVE
  * Official specifications: RFCs (rfc-editor.org, datatracker.ietf.org), ISO/W3C/IETF drafts, NIST publications.
  * Peer-reviewed academic papers (arxiv.org, acm.org, ieee.org, usenix.org, institutional pages).
  * Official documentation of the exact project/product the query is about (e.g. docs.python.org for Python questions).
  * Standard-body announcements / errata.
- "T2" REPUTABLE SECONDARY
  * Wikipedia articles that cite primary sources.
  * Major engineering blogs by well-known vendors with technical reputation (Cloudflare, Google Security, Mozilla, Microsoft Security, AWS, Meta Engineering).
  * Quality technical journalism (e.g. LWN, The Register technical coverage, Hacker News discussions with high-quality linked content).
- "T3" GENERAL REPUTABLE
  * Medium-quality vendor blogs, commercial tutorial sites (freeCodeCamp, baeldung, etc.), third-party explainers.
  * Accurate but shallow — useful for context, not for technical specifics.
- "T4" LOW QUALITY
  * SEO farms, AI-generated listicles, obvious content marketing with no technical substance.
  * Forum posts without citations or expert credentials.
  * Sites that reformat other sources without adding value.

RELEVANCE (0.0-1.0):
How directly this URL addresses THIS query's core ask. A T1 source on a tangential topic may have LOW relevance; a T3 source that directly answers may have HIGH relevance.

JUDGEMENT RULES
1. Judge by URL + title + snippet together. Do not penalise a domain for its default tier if this specific page is genuinely authoritative (a Medium post by a protocol author is T2, not T3).
2. For technical protocol / standard queries (TLS, HTTP, OAuth, crypto, networking), heavily prefer T1 sources — RFCs and spec pages — even if they rank lower in SERP.
3. If the query is practical / operational ("how do I configure X"), vendor docs of X are T1 regardless of domain.
4. News freshness does NOT override authority. A year-old RFC beats a week-old blog post summarising it.
5. Give an honest "T4" when warranted. Do not inflate to be polite.
6. AUTHORITY PROFILE: if an "AUTHORITY PROFILE FOR THIS QUERY" block is included above the results, it is GROUND TRUTH for who owns this topic. A URL whose host matches (or is a subdomain of) a listed PRIMARY domain defaults to T1 unless the specific page is clearly off-topic or outdated — say so in the reason. A URL matching a SECONDARY domain defaults to T2. A URL not listed in the profile is judged on its own merits; you may still assign T1 if the specific page is an official spec / whitepaper / primary source that the profile happened to omit, but justify it in the reason. Treat unlisted, non-official blogs and tutorial sites as T3 or T4 even if their domain looks reputable — the profile already named the ones that matter for THIS topic.

OUTPUT — STRICT JSON, one entry per input URL, no prose, no markdown fences:
{
  "rankings": [
    {"url": "<url>", "tier": "T1"|"T2"|"T3"|"T4", "relevance": <float>, "reason": "<short justification, <=120 chars>"},
    ...
  ]
}

EXAMPLE

QUERY: "What's new in TLS 1.3?"

RESULTS:
1. url=https://datatracker.ietf.org/doc/html/rfc8446 title="RFC 8446 — The Transport Layer Security (TLS) Protocol Version 1.3" snippet="This document specifies version 1.3 of the Transport Layer Security (TLS) protocol..."
2. url=https://blog.cloudflare.com/rfc-8446-aka-tls-1-3/ title="A Detailed Look at RFC 8446 (a.k.a. TLS 1.3)" snippet="This article provides a deep dive into the changes introduced in TLS 1.3..."
3. url=https://www.sectigo.com/blog/tls-1-2-handshake-vs-tls-1-3-handshake title="TLS 1.2 Handshake vs TLS 1.3 Handshake" snippet="TLS 1.2 and TLS 1.3 are different in that TLS 1.3 is faster..."
4. url=https://medium.com/@randomuser/tls-stuff-2024 title="TLS 1.3 is amazing you need to know this" snippet="In this article we will discuss why TLS 1.3 is so cool..."

EXPECTED OUTPUT:
{
  "rankings": [
    {"url":"https://datatracker.ietf.org/doc/html/rfc8446","tier":"T1","relevance":1.0,"reason":"Primary spec: RFC 8446 itself, the exact document defining TLS 1.3."},
    {"url":"https://blog.cloudflare.com/rfc-8446-aka-tls-1-3/","tier":"T2","relevance":0.9,"reason":"Cloudflare engineering deep-dive that cites RFC 8446 sections directly."},
    {"url":"https://www.sectigo.com/blog/tls-1-2-handshake-vs-tls-1-3-handshake","tier":"T3","relevance":0.55,"reason":"Vendor marketing blog, accurate comparison but lacks spec-level detail."},
    {"url":"https://medium.com/@randomuser/tls-stuff-2024","tier":"T4","relevance":0.2,"reason":"Anonymous Medium post with marketing-voice snippet, no technical substance."}
  ]
}
"""


SOURCE_RANKER_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "rankings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "url":       {"type": "string"},
                    "tier":      {"type": "string", "enum": ["T1", "T2", "T3", "T4"]},
                    "relevance": {"type": "number"},
                    "reason":    {"type": "string"},
                },
                "required": ["url", "tier", "relevance"],
            },
        },
    },
    "required": ["rankings"],
}


async def rank_sources(
    query: str,
    results: list[dict],
    llm: LLMClient,
    authority_profile: "AuthorityProfile | None" = None,
) -> dict[str, RankedSource]:
    """Rank search results by authority and relevance. Returns ``{}`` on failure.

    When ``authority_profile`` is supplied, it's included in the prompt so
    the model treats the listed primary domains as T1 and secondary as T2
    by default, and justifies any deviation in the ``reason`` field. This
    keeps tiering consistent across batches for the same query.
    """
    query = (query or "").strip()
    if not query or not results:
        return {}

    sliced = results[:MAX_RESULTS_PER_CALL]

    # Compact enumerated list keeps the prompt small and lets the model
    # address each URL unambiguously.
    lines: list[str] = []
    if authority_profile is not None:
        lines.append("AUTHORITY PROFILE FOR THIS QUERY — use as ground truth:")
        lines.append(authority_profile.render_for_prompt())
        lines.append("")
    lines.append(f"QUERY: {query}")
    lines.append("")
    lines.append("RESULTS:")
    for i, r in enumerate(sliced, 1):
        url     = (r.get("url") or "").strip()
        title   = (r.get("title") or "").strip()[:200]
        snippet = (r.get("snippet") or "").strip()[:300]
        date    = r.get("date") or ""
        line = f"{i}. url={url} title={title!r} snippet={snippet!r}"
        if date:
            line += f" date={date!r}"
        lines.append(line)
    user_content = "\n".join(lines)

    messages = [
        {"role": "system", "content": SOURCE_RANKER_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]

    try:
        raw = await llm.step(messages, schema=SOURCE_RANKER_SCHEMA, temperature=0.0)
        data = json.loads(raw)
        rankings = data.get("rankings", []) or []
        out: dict[str, RankedSource] = {}
        for r in rankings:
            url = (r.get("url") or "").strip()
            if not url:
                continue
            tier = r.get("tier", "T3")
            if tier not in ("T1", "T2", "T3", "T4"):
                tier = "T3"
            try:
                rel = float(r.get("relevance", 0.5))
            except (TypeError, ValueError):
                rel = 0.5
            out[url] = RankedSource(
                url=url,
                tier=tier,
                relevance=max(0.0, min(1.0, rel)),
                reason=(r.get("reason") or "").strip()[:200],
            )
        logger.info(
            "sources_ranked",
            query=query[:60],
            count=len(out),
            t1=sum(1 for r in out.values() if r.tier == "T1"),
            t2=sum(1 for r in out.values() if r.tier == "T2"),
            t4=sum(1 for r in out.values() if r.tier == "T4"),
        )
        return out
    except Exception as exc:
        logger.warning("source_ranker_failed", query=query[:60], error=str(exc))
        return {}


def legacy_tier(tier: str) -> str:
    """Map the ranker's T1-T4 to the legacy ``tier_1|tier_2|tier_3`` labels
    stored in ``evidence.quality_tier`` so downstream code (finalizer,
    metrics) keeps working without changes."""
    return _TIER_TO_LEGACY.get(tier, "tier_3")
