"""Decompose a research query into a hierarchical research plan.

Two-level decomposition:
1. Level 1 (LLM reasoning): Break query into high-level research stages
2. Level 2 (LLM reasoning): For each stage, generate specific search queries

Fallback: deterministic rule-based decomposition if LLM fails.
"""

from __future__ import annotations

import json
import re


def deterministic_decompose(query: str) -> list[tuple[str, str, list[str]]]:
    """Rule-based query decomposition into (stage_name, description, [search_queries]).

    Returns list of tuples: (stage_name, stage_description, search_queries).
    """
    q = query.strip().rstrip("?").lower()

    # Extract core topic (remove question words and auxiliaries)
    core = re.sub(
        r"^(?:how|what|why|when|where|who|which|can|could|should|would|does|did|do|is|are|was|were|give|tell|explain|describe|show)\s+"
        r"(?:me\s+)?(?:to\s+|about\s+|is\s+|are\s+|the\s+|does\s+|do\s+)?",
        "", q, flags=re.IGNORECASE
    ).strip()
    if not core:
        core = q

    # Detect comparison queries
    compare_patterns = [
        r"(.+?)\s+(?:vs\.?|versus|compared?\s+(?:to|with)|or)\s+(.+)",
        r"(?:compare|difference|differences)\s+(?:between\s+)?(.+?)\s+(?:and|vs\.?)\s+(.+)",
    ]
    for pattern in compare_patterns:
        m = re.search(pattern, q, re.IGNORECASE)
        if m:
            a, b = m.group(1).strip(), m.group(2).strip()
            return [
                ("Background A", f"Understanding {a}", [
                    f"what is {a}", f"{a} definition overview", f"{a} key features"
                ]),
                ("Background B", f"Understanding {b}", [
                    f"what is {b}", f"{b} definition overview", f"{b} key features"
                ]),
                ("Comparison", f"Direct comparison of {a} and {b}", [
                    f"{a} vs {b} comparison", f"{a} vs {b} differences similarities",
                    f"{a} vs {b} pros cons advantages disadvantages"
                ]),
                ("Use cases", f"When to use {a} vs {b}", [
                    f"when to use {a} vs {b}", f"{a} vs {b} best for which scenarios"
                ]),
            ]

    # Detect multi-part queries
    parts = re.split(r"\s+(?:and|also|plus|as well as|,\s*and)\s+", q)
    if len(parts) >= 2:
        stages = []
        for part in parts:
            part = part.strip()
            if part:
                stages.append((
                    part.title(),
                    f"Research about {part}",
                    [part, f"{part} detailed explanation", f"{part} examples applications"]
                ))
        return stages[:6]

    # How-to queries (including "how does X work")
    if q.startswith(("how to", "how do", "how can", "how does", "how is", "how are", "steps to")):
        return [
            ("Fundamentals", f"What is {core} and why it matters", [
                f"what is {core}", f"{core} definition overview"
            ]),
            ("Process", f"Step-by-step methodology for {core}", [
                f"{core} step by step guide", f"{core} process method technique"
            ]),
            ("Requirements", f"What you need for {core}", [
                f"{core} requirements materials tools needed",
                f"{core} prerequisites preparation"
            ]),
            ("Details", f"In-depth instructions for {core}", [
                f"{core} detailed instructions tutorial",
                f"{core} tips best practices"
            ]),
            ("History", f"Historical background and origin of {core}", [
                f"{core} history background origin",
                f"{core} evolution development timeline"
            ]),
        ]

    # What-is queries
    if q.startswith(("what is", "what are", "define", "explain")):
        return [
            ("Definition", f"Core definition and concept of {core}", [
                f"{core} definition explanation", f"what is {core}"
            ]),
            ("Mechanism", f"How {core} works internally", [
                f"{core} how it works mechanism", f"{core} technical details inner workings"
            ]),
            ("Classification", f"Types, categories, and taxonomy of {core}", [
                f"{core} types categories classification", f"{core} taxonomy varieties"
            ]),
            ("Applications", f"Real-world uses and examples of {core}", [
                f"{core} examples applications use cases", f"{core} practical real world uses"
            ]),
            ("Context", f"Historical development and significance of {core}", [
                f"{core} history development evolution", f"{core} importance significance impact"
            ]),
        ]

    # Why queries
    if q.startswith("why"):
        return [
            ("Causes", f"Primary causes and reasons behind {core}", [
                f"{core} causes reasons", f"{core} root cause factors"
            ]),
            ("Mechanism", f"The underlying mechanism explaining {core}", [
                f"{core} explanation mechanism how", f"{core} scientific explanation"
            ]),
            ("Evidence", f"Research and evidence supporting {core}", [
                f"{core} evidence research studies", f"{core} data statistics proof"
            ]),
            ("Consequences", f"Effects and implications of {core}", [
                f"{core} effects consequences impact", f"{core} implications outcomes"
            ]),
        ]

    # Generic query
    return [
        ("Overview", f"General understanding of {core}", [
            f"{core} overview definition", f"what is {core}"
        ]),
        ("Details", f"In-depth technical details of {core}", [
            f"{core} detailed explanation", f"{core} technical details how it works"
        ]),
        ("Components", f"Key parts and structure of {core}", [
            f"{core} key components parts structure", f"{core} anatomy breakdown elements"
        ]),
        ("Applications", f"Practical uses and examples of {core}", [
            f"{core} practical applications examples", f"{core} use cases real world"
        ]),
        ("State of art", f"Current state and recent developments in {core}", [
            f"{core} current state latest developments", f"{core} recent news trends 2024 2025"
        ]),
    ]


def parse_stages_response(raw: str) -> list[dict]:
    """Parse Level 1 LLM response: research stages.

    Returns list of dicts with 'name', 'description', 'why_needed'.
    """
    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(raw[start:end])
            stages = data.get("stages", [])
            if isinstance(stages, list) and len(stages) >= 2:
                return [
                    {
                        "name": str(s.get("name", f"Stage {i+1}")),
                        "description": str(s.get("description", "")),
                        "why_needed": str(s.get("why_needed", "")),
                    }
                    for i, s in enumerate(stages)
                    if isinstance(s, dict)
                ]
    except (json.JSONDecodeError, ValueError):
        pass
    return []


def parse_queries_response(raw: str) -> list[str]:
    """Parse Level 2 LLM response: search queries for a stage.

    Returns list of search query strings.
    """
    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(raw[start:end])
            # Try various field names
            for key in ("search_queries", "queries", "sub_queries", "searches"):
                if key in data and isinstance(data[key], list):
                    return [str(q).strip() for q in data[key] if str(q).strip() and len(str(q).strip()) > 3]
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: line parsing
    lines = raw.strip().split("\n")
    queries = []
    for line in lines:
        line = re.sub(r"^[\d\.\-\*\)\]\>]+\s*", "", line.strip())
        if line and len(line) > 5:
            queries.append(line)
    return queries[:5]
