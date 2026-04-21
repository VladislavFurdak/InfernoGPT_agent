"""Authority profile — a per-query step that names the canonical sources for the topic.

Why a separate step
===================

The source ranker (§9b.2) judges each URL individually against a generic
tier rubric. Without a stable reference point for "who is authoritative
for THIS topic", each ranker call has to rediscover the answer — and
different batches of results can end up with inconsistent tiering.

The authority profile is a ONE-TIME upstream decision: given the query,
name the 3-5 organisations / projects / standards bodies that OWN the
topic, and the 3-5 well-known secondary venues that reliably write about
it. Every downstream source-ranker call then uses this profile as ground
truth: a URL from a listed primary authority gets T1, a listed secondary
gets T2, anything else is judged on its own merits.

Examples the prompt is tuned for
================================

Query: "что такое делегаты" (C# language feature)
  primary:   [Microsoft — learn.microsoft.com, docs.microsoft.com, dotnet.microsoft.com]
             — reason: Microsoft designed and maintains C# and .NET.
  secondary: [Stack Overflow, Jon Skeet's blog, dotnet/csharplang on GitHub]

Query: "What's new in TLS 1.3?"
  primary:   [IETF — datatracker.ietf.org, rfc-editor.org; NIST]
             — reason: IETF published RFC 8446; NIST maintains crypto guidance.
  secondary: [Cloudflare engineering blog, OpenSSL docs, Mozilla TLS]

Query: "Rust async/await internals"
  primary:   [rust-lang.org, docs.rs, doc.rust-lang.org]
             — reason: the Rust project owns the language and tokio/futures crates.
  secondary: [Tokio docs (tokio.rs), without.boats blog, Rust RFCs repo]

Contract
========

Input:  raw query.
Output: ``AuthorityProfile`` with:
  - ``topic``              — one-line description of the domain
  - ``primary_authorities``   — list of canonical sources (domain, name, why)
  - ``secondary_authorities`` — list of reputable secondary venues
  - ``reasoning``          — one-sentence justification

On any failure returns ``None`` — downstream ranker then falls back to its
generic rubric.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.logging_.logger import get_logger

if TYPE_CHECKING:
    from src.llm.client import LLMClient

logger = get_logger(__name__)


@dataclass(slots=True, frozen=True)
class AuthoritySource:
    """One named authoritative source for the current topic."""

    name:   str   # "Microsoft Learn", "IETF", "rust-lang.org"
    domain: str   # canonical domain or URL prefix — e.g. "learn.microsoft.com"
    why:    str   # one-line justification — "Microsoft designed C# and .NET"


@dataclass(slots=True, frozen=True)
class AuthorityProfile:
    """Per-query decision of which sources OWN the topic.

    Passed by reference through the session into ``rank_sources`` so every
    batch of search results is judged against the same authority context.
    """

    topic:                 str  # one-line domain description
    primary_authorities:   list[AuthoritySource] = field(default_factory=list)
    secondary_authorities: list[AuthoritySource] = field(default_factory=list)
    reasoning:             str = ""

    def render_for_prompt(self) -> str:
        """Compact text block for inclusion in the ranker prompt."""
        lines = [f"TOPIC: {self.topic}"]
        if self.primary_authorities:
            lines.append("PRIMARY (T1 by default — the topic's owners):")
            for a in self.primary_authorities[:6]:
                lines.append(f"  - {a.name} <{a.domain}> — {a.why}")
        if self.secondary_authorities:
            lines.append("SECONDARY (T2 by default — reputable venues):")
            for a in self.secondary_authorities[:6]:
                lines.append(f"  - {a.name} <{a.domain}> — {a.why}")
        return "\n".join(lines)


AUTHORITY_PROFILE_SYSTEM_PROMPT = """You read a research query and name the CANONICAL sources of truth for its topic, so a downstream source ranker can tier URLs consistently.

This is a one-shot upstream decision. You are NOT answering the query. You are deciding: for THIS specific topic, which organisations, projects, or standards bodies own it, and which well-known secondary venues reliably cover it?

FIELDS
- topic              : one short sentence naming the domain. Do not repeat the query — translate it. Example: for "что такое делегаты" the topic is "C# language feature (delegates) on the .NET platform".
- primary_authorities: 2-5 canonical owners. Each entry has {name, domain, why}. These are the entities that DESIGN, PUBLISH, or OFFICIALLY MAINTAIN the thing the query is about. A URL from one of these domains will default to T1 in the ranker.
- secondary_authorities: 2-5 reputable secondary venues. Well-known engineering blogs, standards-adjacent organisations, high-signal community resources. A URL from these defaults to T2.
- reasoning          : one sentence explaining HOW you decided who counts as primary for this topic.

RULES FOR PICKING PRIMARY AUTHORITIES
1. Language / runtime / framework queries: the vendor or steward.
   - C# / .NET          -> Microsoft (learn.microsoft.com, dotnet.microsoft.com, docs.microsoft.com)
   - Python             -> Python Software Foundation (docs.python.org, python.org, PEPs at peps.python.org)
   - Rust               -> rust-lang.org, doc.rust-lang.org, docs.rs
   - Go                 -> go.dev, pkg.go.dev
   - Java               -> Oracle (docs.oracle.com/javase, openjdk.org)
   - JavaScript / web   -> MDN (developer.mozilla.org), ECMA (ecma-international.org), WHATWG
   - TypeScript         -> typescriptlang.org, Microsoft
2. Protocols, RFCs, internet standards:
   - IETF (datatracker.ietf.org, rfc-editor.org) — for any RFC-defined protocol.
   - W3C, WHATWG — for web standards.
   - NIST — for crypto / security guidance.
   - ISO — for ISO standards.
3. Specific products / libraries: the product's own domain is primary.
   - Kubernetes         -> kubernetes.io
   - PostgreSQL         -> postgresql.org
   - React              -> react.dev
   - Django             -> djangoproject.com
   - Tokio              -> tokio.rs (for async Rust)
4. Scientific / mathematical / medical topics: peer-reviewed bodies and primary journals.
   - NASA / NIH / CDC / WHO / IAEA — domain-specific official bodies.
   - arXiv / ACM / IEEE — peer-reviewed publication venues.
5. Historical / cultural / factual: national institutions or well-cited encyclopaedic sources.
   - National archives, Wikipedia (only when it cites primary sources), Britannica.
6. When in doubt, prefer the SMALLEST, most specific authority. "Microsoft" is better than "microsoft.com" because the learn subdomain is where C# lives.

SECONDARY AUTHORITIES
Engineering blogs of reputable firms that FREQUENTLY write about the topic:
- Cloudflare blog (protocols, crypto, web perf)
- Google Security / Project Zero (security, crypto)
- Mozilla (web, security)
- Jon Skeet (C#)
- Rachel by the Bay / without.boats / Rust authors (systems)
- LWN.net (Linux kernel)
- Hacker News curated content is NOT a secondary authority — skip it.

OUTPUT FORMAT — STRICT JSON, no prose, no markdown fences:
{
  "topic": "<short domain description>",
  "primary_authorities": [
    {"name": "<display name>", "domain": "<canonical domain or URL prefix>", "why": "<one-line reason>"}
  ],
  "secondary_authorities": [
    {"name": "<display name>", "domain": "<domain>", "why": "<one-line reason>"}
  ],
  "reasoning": "<one sentence on how you decided>"
}

EXAMPLE 1

Query: "что такое делегаты"
{
  "topic": "C# language feature — delegates — on the .NET platform.",
  "primary_authorities": [
    {"name": "Microsoft Learn (C# docs)", "domain": "learn.microsoft.com/en-us/dotnet/csharp", "why": "Microsoft designed C# and publishes the official language reference here."},
    {"name": ".NET API Browser", "domain": "learn.microsoft.com/en-us/dotnet/api", "why": "Canonical reference for System.Delegate, Action<T>, Func<T,TResult>, Predicate<T>."},
    {"name": "C# language design repo", "domain": "github.com/dotnet/csharplang", "why": "Primary source for language design discussions and specification drafts."}
  ],
  "secondary_authorities": [
    {"name": "Stack Overflow (C# tag)", "domain": "stackoverflow.com/questions/tagged/c%23", "why": "High-signal Q&A for idiomatic delegate usage with expert answers."},
    {"name": "Jon Skeet's blog", "domain": "codeblog.jonskeet.uk", "why": "Widely cited C# author — deep posts on delegates, events, closures."}
  ],
  "reasoning": "Microsoft owns C# and the .NET platform, so their docs and language-design repo are the canonical authority for the delegates feature."
}

EXAMPLE 2

Query: "What's new in TLS 1.3?"
{
  "topic": "Transport Layer Security protocol, version 1.3 changes vs 1.2.",
  "primary_authorities": [
    {"name": "IETF Datatracker (RFC 8446)", "domain": "datatracker.ietf.org/doc/html/rfc8446", "why": "RFC 8446 is the normative specification of TLS 1.3."},
    {"name": "RFC Editor", "domain": "rfc-editor.org", "why": "Canonical publication venue for RFCs including 8446."},
    {"name": "NIST", "domain": "nist.gov", "why": "Publishes US government crypto guidance (SP 800-52) that references TLS 1.3 compliance."}
  ],
  "secondary_authorities": [
    {"name": "Cloudflare blog", "domain": "blog.cloudflare.com", "why": "In-depth engineering explainers on TLS 1.3 handshake and 0-RTT."},
    {"name": "OpenSSL documentation", "domain": "openssl.org/docs", "why": "Major reference implementation — documents the exact set of supported ciphers and modes."},
    {"name": "Mozilla Server Side TLS", "domain": "wiki.mozilla.org/Security/Server_Side_TLS", "why": "Widely used configuration guidance for deploying TLS 1.3."}
  ],
  "reasoning": "TLS 1.3 is an IETF standard specified by RFC 8446, so the IETF datatracker and RFC Editor are primary; NIST and major reference implementations are the most trusted secondaries."
}
"""


AUTHORITY_PROFILE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "topic":     {"type": "string"},
        "reasoning": {"type": "string"},
        "primary_authorities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name":   {"type": "string"},
                    "domain": {"type": "string"},
                    "why":    {"type": "string"},
                },
                "required": ["name", "domain"],
            },
        },
        "secondary_authorities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name":   {"type": "string"},
                    "domain": {"type": "string"},
                    "why":    {"type": "string"},
                },
                "required": ["name", "domain"],
            },
        },
    },
    "required": ["topic", "primary_authorities"],
}


def _parse_source(d: dict) -> AuthoritySource | None:
    name   = (d.get("name")   or "").strip()
    domain = (d.get("domain") or "").strip()
    why    = (d.get("why")    or "").strip()
    if not name or not domain:
        return None
    return AuthoritySource(name=name[:120], domain=domain[:200], why=why[:240])


async def build_authority_profile(
    query: str,
    llm: LLMClient,
) -> AuthorityProfile | None:
    """Produce an ``AuthorityProfile`` for the query. Returns ``None`` on any failure."""
    query = (query or "").strip()
    if not query:
        return None

    messages = [
        {"role": "system", "content": AUTHORITY_PROFILE_SYSTEM_PROMPT},
        {"role": "user",   "content": f"Query: {query}"},
    ]

    try:
        raw = await llm.step(messages, schema=AUTHORITY_PROFILE_SCHEMA, temperature=0.1)
        data = json.loads(raw)
        primary   = [p for p in (_parse_source(x) for x in (data.get("primary_authorities")   or [])) if p][:6]
        secondary = [p for p in (_parse_source(x) for x in (data.get("secondary_authorities") or [])) if p][:6]
        if not primary:
            logger.warning("authority_profile_empty_primary", query=query[:60])
            return None
        profile = AuthorityProfile(
            topic=(data.get("topic") or "").strip()[:240],
            primary_authorities=primary,
            secondary_authorities=secondary,
            reasoning=(data.get("reasoning") or "").strip()[:300],
        )
        logger.info(
            "authority_profile_built",
            query=query[:60],
            topic=profile.topic[:80],
            primary_n=len(primary),
            secondary_n=len(secondary),
        )
        return profile
    except Exception as exc:
        logger.warning("authority_profile_failed", query=query[:60], error=str(exc))
        return None
