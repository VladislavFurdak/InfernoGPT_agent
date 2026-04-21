"""Query empathy — a short LLM-driven step that asks "what does this user actually want?"

Motivation
==========

Classification (``complexity`` + ``intent``) decides the pipeline shape but
not the ANSWER shape. Two queries with the same ``complex/learn`` label can
want radically different deliverables:

  - "что такое делегаты" (C# learner) -> wants a short definition + a
    minimal working code example + the two or three most common use-cases.
  - "explain how Raft handles leader election" (distributed-systems
    learner) -> wants a step-by-step walkthrough of the state machine with
    message-exchange diagrams and the edge cases.

Both are ``complex/learn``, but the ideal answers look nothing alike. A
single generic "comprehensive report" prompt produces 5 paragraphs of the
same remote-control analogy for the first query because nothing told the
finalizer that code is the primary deliverable.

This module asks the LLM to empathise with the human behind the query and
produce a compact "user brief" the finalizer can condition on.

Contract
========

Input:  the raw query string.
Output: ``UserBrief`` with five fields, or ``None`` on any failure.

Crash-safety: never raises to the caller — the run continues without a
brief if the LLM is unavailable or returns malformed JSON.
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
class UserBrief:
    """A short empathy-driven reading of what the user wants.

    All fields are short strings (or short string lists). The brief is
    passed by VALUE into finalizer prompts, so size matters — the entire
    brief, formatted, should stay under ~600 characters.
    """

    what_user_wants: str          # 1-2 sentence plain-language reading of the goal
    expected_shape: str           # one-line description of the answer format
    must_include: list[str] = field(default_factory=list)  # concrete items that MUST appear
    must_avoid: list[str] = field(default_factory=list)    # items that would disappoint
    audience_level: str = ""      # "beginner" | "intermediate" | "expert" | ""

    def render_for_prompt(self) -> str:
        """Format the brief for inclusion in a downstream prompt."""
        lines = [
            f"USER_WANTS: {self.what_user_wants}",
            f"EXPECTED_SHAPE: {self.expected_shape}",
        ]
        if self.must_include:
            lines.append("MUST_INCLUDE: " + "; ".join(self.must_include[:5]))
        if self.must_avoid:
            lines.append("MUST_AVOID: "   + "; ".join(self.must_avoid[:5]))
        if self.audience_level:
            lines.append(f"AUDIENCE: {self.audience_level}")
        return "\n".join(lines)


EMPATHY_SYSTEM_PROMPT = """You read a human's research query and produce a short brief of what they ACTUALLY want from the answer — the shape, the required ingredients, and the pitfalls that would disappoint them.

This brief will be given to a report writer downstream. Your job is not to answer the query; it is to describe what a good answer looks like for THIS specific human.

BRIEF FIELDS
- what_user_wants  : one or two plain sentences stating the human's underlying goal, in their language where possible. Do not repeat the query verbatim — translate it into a goal.
- expected_shape   : one line describing the answer format. Examples: "definition + minimal code example + 2 concrete use-cases", "step-by-step walkthrough with state transitions", "ranked shortlist with tradeoffs table", "RFC-grounded technical changelog with before/after diffs".
- must_include     : 2-5 concrete items the answer MUST contain for this human to feel helped. Be specific, not generic ("minimal C# delegate declaration and invocation", not "examples"). For programming queries ALWAYS include at least one runnable code example as an item. For protocol/standard queries include at least one primary-source reference (RFC number, spec section).
- must_avoid       : 2-5 concrete failure modes that would disappoint. Examples: "repeating the same analogy across multiple sections", "marketing-voice prose without technical content", "abstract explanations without a single code example", "over-long answer when a three-line one suffices".
- audience_level   : one of "beginner" | "intermediate" | "expert", inferred from the query's phrasing and terminology.

RULES
1. Detect the domain (programming language, protocol, tool, concept) and shape the brief accordingly.
2. For programming queries (any mention of a language like C#, Python, Rust, Go, or an API / library / framework / language feature like "delegate", "closure", "decorator", "generic", "interface"): code is the primary deliverable. must_include MUST contain a specific code-example item. must_avoid MUST contain "no code examples" or equivalent.
3. For "what's new / what changed in X" queries about technical standards: must_include MUST contain the primary spec reference (RFC number if applicable). must_avoid MUST contain "lacks primary-source grounding".
4. LIST-SHAPED ANSWERS: whenever the query asks for a SET of things — "what's new in X", "differences between A and B", "features of X", "steps to do Y", "options for Z", "removed/added items", "list of …", "perechisli / перечисли / список" — the expected_shape MUST explicitly name a Markdown bullet or numbered list as the primary form. must_avoid MUST contain an item against stringing enumerated items into a comma-separated prose paragraph. Prose is only for the connective sentences around the list.
5. Write in the query's language (e.g. Russian query -> Russian brief) when reasonable. Field KEYS stay English; VALUES follow the user's language.
6. Do not pad. A three-item must_include beats a padded five-item one.
7. Output STRICT JSON, no prose, no markdown fences.

EXAMPLE 1

Query: "что такое делегаты"
{
  "what_user_wants": "Понять что такое делегаты в C# и как их использовать на практике.",
  "expected_shape": "Короткое определение -> минимальный работающий C# пример -> 2-3 типичных use-case (события, callbacks, LINQ).",
  "must_include": [
    "минимальный C# фрагмент: объявление делегата, присвоение метода, вызов",
    "пример использования Func<T, TResult> или Action<T>",
    "связь делегатов с событиями (event keyword)"
  ],
  "must_avoid": [
    "5 параграфов без единого блока кода",
    "повторение одной и той же аналогии в каждой секции",
    "маркетинговые формулировки уровня 'delegates make your code flexible'"
  ],
  "audience_level": "intermediate"
}

EXAMPLE 2

Query: "What's new in TLS 1.3?"
{
  "what_user_wants": "Understand the concrete protocol-level changes TLS 1.3 introduced compared to TLS 1.2 — what was removed, what was added, and what to watch out for.",
  "expected_shape": "Changelog grouped by area (handshake, crypto, removed legacy, 0-RTT), grounded in RFC 8446 section references, with explicit diff versus TLS 1.2.",
  "must_include": [
    "reference to RFC 8446 and at least one section number",
    "list of removed items: static RSA, static DH, renegotiation, compression, DSA",
    "handshake change: 1-RTT vs 2-RTT and what's encrypted after ServerHello",
    "0-RTT replay-attack caveat"
  ],
  "must_avoid": [
    "vendor marketing summaries with no spec grounding",
    "generic 'faster and safer' without naming the specific mechanisms",
    "skipping the TLS 1.2 comparison"
  ],
  "audience_level": "intermediate"
}

EXAMPLE 3

Query: "capital of France"
{
  "what_user_wants": "Quick factual lookup of the capital city.",
  "expected_shape": "One short sentence.",
  "must_include": ["the city name (Paris)"],
  "must_avoid": ["multi-paragraph expansion", "history lecture"],
  "audience_level": "beginner"
}
"""


EMPATHY_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "what_user_wants": {"type": "string"},
        "expected_shape":  {"type": "string"},
        "must_include":    {"type": "array", "items": {"type": "string"}},
        "must_avoid":      {"type": "array", "items": {"type": "string"}},
        "audience_level":  {"type": "string"},
    },
    "required": ["what_user_wants", "expected_shape"],
}


async def build_user_brief(
    query: str,
    llm: LLMClient,
) -> UserBrief | None:
    """Produce a ``UserBrief`` for the query. Returns ``None`` on any failure."""
    query = (query or "").strip()
    if not query:
        return None

    messages = [
        {"role": "system", "content": EMPATHY_SYSTEM_PROMPT},
        {"role": "user",   "content": f"Query: {query}"},
    ]

    try:
        raw = await llm.step(messages, schema=EMPATHY_SCHEMA, temperature=0.2)
        data = json.loads(raw)
        brief = UserBrief(
            what_user_wants=(data.get("what_user_wants") or "").strip()[:400],
            expected_shape=(data.get("expected_shape") or "").strip()[:300],
            must_include=[s.strip()[:200] for s in (data.get("must_include") or []) if isinstance(s, str) and s.strip()][:5],
            must_avoid=[s.strip()[:200]   for s in (data.get("must_avoid")   or []) if isinstance(s, str) and s.strip()][:5],
            audience_level=(data.get("audience_level") or "").strip().lower()[:32],
        )
        logger.info(
            "user_brief_built",
            query=query[:60],
            shape=brief.expected_shape[:80],
            audience=brief.audience_level,
            include_n=len(brief.must_include),
            avoid_n=len(brief.must_avoid),
        )
        return brief
    except Exception as exc:
        logger.warning("user_brief_failed", query=query[:60], error=str(exc))
        return None
