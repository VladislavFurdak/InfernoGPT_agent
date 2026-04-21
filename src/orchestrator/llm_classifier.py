"""LLM-based query classifier — replaces regex heuristics with a prompt.

Contract
========

Input:  natural-language query (any language).
Output: ``(QueryComplexity, QueryIntent, reasoning)`` tuple.

The LLM is asked to judge two orthogonal axes:

1. **Complexity** — how many pipeline phases are warranted?
   - ``simple``   — single self-contained fact, one SERP lookup is enough
   - ``moderate`` — focused multi-step (needs comparison or analysis but
     the scope is narrow, e.g. "compare A and B")
   - ``complex``  — multi-faceted / technical / open-ended (needs
     decomposition into 4-6 sub-topics, e.g. "what's new in TLS 1.3",
     "impact of X on Y across sectors")

2. **Intent** — what shape should the answer take?
   - ``fact``     — a direct short answer (dates, numbers, definitions)
   - ``decision`` — user wants a ranked choice ("best X", "which Y")
   - ``learn``    — user wants structured understanding (explanation,
     tutorial, technical deep-dive) — use for any query about protocols,
     standards, architectures, algorithms by default
   - ``clarify``  — query is contradictory / nonsensical

Crash-safety: on parse error, LLM timeout, or any exception, the caller
falls back to the regex classifier in ``query_classifier``. This module
never raises to its caller — it returns ``None`` on failure.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from src.logging_.logger import get_logger
from src.orchestrator.query_classifier import QueryComplexity, QueryIntent

if TYPE_CHECKING:
    from src.llm.client import LLMClient

logger = get_logger(__name__)


CLASSIFIER_SYSTEM_PROMPT = """You are a query router for a research agent. Classify ONE query along two axes and return STRICT JSON.

AXIS 1 — complexity (how many pipeline phases are warranted):
- "simple"   : a single self-contained fact answerable from one or two SERP results. Examples: "capital of Spain", "TCP vs UDP definition", "population of Tokyo 2024".
- "moderate" : a focused multi-step question with a narrow scope (comparison of two specific things, a how-to with 2-3 steps). Examples: "compare SQLite and DuckDB for analytics", "how to install Postgres on Ubuntu".
- "complex"  : multi-faceted, technical, or open-ended. Needs decomposition into 4-6 sub-topics and evidence from several sources. Examples: "what's new in TLS 1.3", "impact of GDPR on SaaS architecture", "design tradeoffs of Raft vs Paxos", "explain how QUIC achieves 0-RTT".

AXIS 2 — intent (what shape should the answer take):
- "fact"     : user wants a direct short answer (dates, numbers, single-sentence definitions). Pair this with "simple" almost always.
- "decision" : user wants a ranked recommendation among alternatives. Signal words: "best", "which should I", "recommend", "top".
- "learn"    : user wants structured understanding — an explanation, a technical deep-dive, a tutorial, or a "what changed / what's new" survey. DEFAULT for any question about protocols, standards, algorithms, architectures, or anything where a knowledgeable reader expects multiple paragraphs with technical specifics.
- "clarify"  : query is contradictory, nonsensical, or so ambiguous that no good answer is possible without asking back. Rare.

KEY RULE for technical topics:
"What's new in X?" / "What changed in X?" / "Updates to X?" where X is a protocol, standard, library, or algorithm is NEVER "simple/fact". It is at minimum "complex/learn" because a knowledgeable reader expects: spec references (RFCs, papers), concrete removed/added features, comparison with the predecessor version, implementation caveats. Route accordingly.

Return STRICT JSON, no prose, no markdown fences:
{
  "complexity": "simple" | "moderate" | "complex",
  "intent":     "fact" | "decision" | "learn" | "clarify",
  "reasoning":  "<one sentence, max 200 chars, explaining the routing decision>"
}

EXAMPLES:

Query: "capital of France"
{"complexity":"simple","intent":"fact","reasoning":"Single-fact lookup, one SERP result is authoritative."}

Query: "best open-source vector database for 10M embeddings"
{"complexity":"moderate","intent":"decision","reasoning":"Comparison-and-recommend among a small set of known options, focused scope."}

Query: "What's new in TLS 1.3?"
{"complexity":"complex","intent":"learn","reasoning":"Technical protocol update — needs RFC-level specifics: removed ciphers, handshake changes, comparison with TLS 1.2."}

Query: "explain how Raft handles leader election"
{"complexity":"complex","intent":"learn","reasoning":"Distributed-systems algorithm explanation — multi-step mechanism warrants deep technical answer."}

Query: "replace a vehicle in a car"
{"complexity":"simple","intent":"clarify","reasoning":"Contradictory phrasing — cannot answer without user clarification."}
"""


CLASSIFIER_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "complexity": {"type": "string", "enum": ["simple", "moderate", "complex"]},
        "intent":     {"type": "string", "enum": ["fact", "decision", "learn", "clarify"]},
        "reasoning":  {"type": "string"},
    },
    "required": ["complexity", "intent"],
}


async def classify_query_llm(
    query: str,
    llm: LLMClient,
) -> tuple[QueryComplexity, QueryIntent, str] | None:
    """Classify a query via LLM. Returns ``None`` on any failure.

    The caller is expected to fall back to the regex classifier when this
    returns ``None`` — this function never raises.
    """
    query = (query or "").strip()
    if not query:
        return None

    messages = [
        {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
        {"role": "user",   "content": f"Query: {query}"},
    ]

    try:
        raw = await llm.step(messages, schema=CLASSIFIER_SCHEMA, temperature=0.0)
        data = json.loads(raw)
        complexity = QueryComplexity(data["complexity"])
        intent     = QueryIntent(data["intent"])
        reasoning  = (data.get("reasoning") or "").strip()[:240]
        logger.info(
            "llm_classifier",
            query=query[:60],
            complexity=complexity.value,
            intent=intent.value,
            reasoning=reasoning[:120],
        )
        return complexity, intent, reasoning
    except Exception as exc:
        logger.warning("llm_classifier_failed", query=query[:60], error=str(exc))
        return None
