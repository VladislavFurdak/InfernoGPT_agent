"""Classify query complexity and user intent for pipeline routing.

Three complexity levels determine which phases the research pipeline uses:
- SIMPLE:   factual, single-answer queries  → short pipeline
- MODERATE: focused multi-step queries      → medium pipeline (skip PLAN, CRITIC)
- COMPLEX:  multi-faceted deep research     → full pipeline

Four intent types determine answer format and depth:
- FACT:     user wants a quick factual answer (kangaroo, STM32)
- DECISION: user needs to choose between options (best sushi, which framework)
- LEARN:    user wants to understand a topic in depth (relativity, quicksort)
- CLARIFY:  query is ambiguous, agent should offer interpretations

Classification is programmatic (no LLM call) for reliability with 7B models.
"""

from __future__ import annotations

import re
from enum import Enum

from src.orchestrator.state_machine import Phase


class QueryComplexity(str, Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class QueryIntent(str, Enum):
    FACT = "fact"          # "what is X?" → short direct answer
    DECISION = "decision"  # "best X in Y?", "which X should I use?" → ranked options
    LEARN = "learn"        # "explain X", "how does X work?" → progressive deep report
    CLARIFY = "clarify"    # ambiguous query → offer interpretations


# ---------------------------------------------------------------------------
# Allowed phase sets per complexity level
# ---------------------------------------------------------------------------

# SIMPLE: gather evidence, go straight to finalize
SIMPLE_PHASES: frozenset[Phase] = frozenset({
    Phase.INTAKE,
    Phase.EVIDENCE_GATHERING,
    Phase.SYNTHESIZE,
    Phase.FINALIZE,
    Phase.TIMEOUT_FINALIZE,
})

# MODERATE: evidence → analysis → synthesize → finalize (skip PLAN, VERIFY, CRITIC)
MODERATE_PHASES: frozenset[Phase] = frozenset({
    Phase.INTAKE,
    Phase.EVIDENCE_GATHERING,
    Phase.ANALYSIS,
    Phase.SYNTHESIZE,
    Phase.FINALIZE,
    Phase.TIMEOUT_FINALIZE,
})

# COMPLEX: all phases available
COMPLEX_PHASES: frozenset[Phase] = frozenset(Phase)

ALLOWED_PHASES: dict[QueryComplexity, frozenset[Phase]] = {
    QueryComplexity.SIMPLE: SIMPLE_PHASES,
    QueryComplexity.MODERATE: MODERATE_PHASES,
    QueryComplexity.COMPLEX: COMPLEX_PHASES,
}


# ---------------------------------------------------------------------------
# Complexity signals
# ---------------------------------------------------------------------------

# Patterns that signal a SIMPLE factual query
_SIMPLE_PATTERNS: list[re.Pattern] = [
    re.compile(r"^(what|who|when|where|how much|how many|how old|how tall|how far)\b", re.IGNORECASE),
    re.compile(r"^(який|яка|яке|хто|коли|де|скільки|що таке|что такое|кто|когда|где|сколько)\b", re.IGNORECASE),
    re.compile(r"^(was ist|wer ist|wann|wo ist|wie viel)\b", re.IGNORECASE),
    re.compile(r"^(qu['']est.ce que|qui est|combien|où est)\b", re.IGNORECASE),
]

# Patterns that signal COMPLEX multi-faceted research
_COMPLEX_PATTERNS: list[re.Pattern] = [
    # Comparison / analysis
    re.compile(r"\b(compare|comparison|versus|vs\.?|pros and cons|advantages and disadvantages)\b", re.IGNORECASE),
    re.compile(r"\b(analyze|analyse|analysis|evaluate|assessment|impact|implications|consequences)\b", re.IGNORECASE),
    # Multi-part
    re.compile(r"\b(and also|as well as|in addition|furthermore|moreover)\b", re.IGNORECASE),
    re.compile(r"\b(across|between .+ and|among|multiple|various|different .+ sectors)\b", re.IGNORECASE),
    # Deep research
    re.compile(r"\b(research|investigate|in-depth|comprehensive|thorough|detailed analysis)\b", re.IGNORECASE),
    re.compile(r"\b(how does .+ affect|what are the .+ of .+ on)\b", re.IGNORECASE),
    # Multi-question
    re.compile(r"\?.*\?", re.DOTALL),
    # Ukrainian / Russian complex markers
    re.compile(r"\b(порівняй|порівняння|проаналізуй|аналіз|вплив|наслідки|переваги та недоліки)\b", re.IGNORECASE),
    re.compile(r"\b(сравни|сравнение|проанализируй|анализ|влияние|последствия|преимущества и недостатки)\b", re.IGNORECASE),
]

# Threshold: queries shorter than this word count lean SIMPLE
_SHORT_QUERY_WORDS = 8
# Threshold: queries longer than this word count lean COMPLEX
_LONG_QUERY_WORDS = 20


def classify_query(query: str) -> QueryComplexity:
    """Classify query complexity based on text features.

    Uses word count, keyword patterns, and structural signals.
    No LLM call — purely programmatic for reliability.
    """
    query = query.strip()
    if not query:
        return QueryComplexity.SIMPLE

    words = query.split()
    word_count = len(words)

    # --- Score-based classification ---
    # Positive = complex, negative = simple
    score = 0

    # Complex patterns (check first — they override simple question words)
    complex_matches = 0
    for pattern in _COMPLEX_PATTERNS:
        if pattern.search(query):
            complex_matches += 1
    score += complex_matches * 2

    # Simple patterns — only apply if no complex signals found
    has_simple_pattern = False
    if complex_matches == 0:
        for pattern in _SIMPLE_PATTERNS:
            if pattern.search(query):
                has_simple_pattern = True
                score -= 2
                break

    # Word count signals
    if word_count <= 4:
        score -= 2  # very short queries are almost always factual
    elif word_count <= _SHORT_QUERY_WORDS:
        score -= 1
    elif word_count >= _LONG_QUERY_WORDS:
        score += 1

    # Multiple sentences / clauses (commas, semicolons)
    clause_count = len(re.findall(r"[,;]", query))
    if clause_count >= 3:
        score += 1

    # --- Decide ---
    if score <= -2:
        return QueryComplexity.SIMPLE
    elif score >= 2:
        return QueryComplexity.COMPLEX
    else:
        return QueryComplexity.MODERATE


def get_allowed_phases(complexity: QueryComplexity) -> frozenset[Phase]:
    """Return the set of phases allowed for a given complexity level."""
    return ALLOWED_PHASES[complexity]


def reroute_phase(
    requested: Phase,
    complexity: QueryComplexity,
    current: Phase,
) -> Phase:
    """If requested phase is not allowed for this complexity, find the best alternative.

    Returns the requested phase if allowed, otherwise redirects forward
    to the next allowed phase in the pipeline.
    """
    allowed = ALLOWED_PHASES[complexity]

    if requested in allowed:
        return requested

    # Phase pipeline order for forward routing
    _PIPELINE_ORDER: list[Phase] = [
        Phase.INTAKE,
        Phase.PLAN,
        Phase.EVIDENCE_GATHERING,
        Phase.ANALYSIS,
        Phase.VERIFY,
        Phase.SYNTHESIZE,
        Phase.CRITIC,
        Phase.FINALIZE,
    ]

    # Find the next allowed phase after the requested one
    try:
        req_idx = _PIPELINE_ORDER.index(requested)
    except ValueError:
        return requested  # unknown phase, don't touch

    for phase in _PIPELINE_ORDER[req_idx + 1:]:
        if phase in allowed:
            return phase

    # Fallback: FINALIZE is always allowed
    return Phase.FINALIZE


# ---------------------------------------------------------------------------
# Intent detection — what does the human want to DO with the answer?
# ---------------------------------------------------------------------------

# DECISION patterns: user wants to choose between options
_DECISION_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(best|top|recommend|suggest|which .+ should|where .+ find|where .+ buy)\b", re.IGNORECASE),
    re.compile(r"\b(лучший|лучшая|лучшее|топ|порекомендуй|посоветуй|какой .+ выбрать|где .+ найти|где .+ купить)\b", re.IGNORECASE),
    re.compile(r"\b(rating|review|rank|cheapest|fastest|most reliable|alternatives? to)\b", re.IGNORECASE),
    re.compile(r"\b(рейтинг|отзыв|дешевле|быстрее|надежнее|альтернатив)\b", re.IGNORECASE),
    re.compile(r"\b(vs\.?|or\b.+\bor\b|choose between|pick between)\b", re.IGNORECASE),
]

# LEARN patterns: user wants to understand a topic
_LEARN_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(explain|describe|how does .+ work|how .+ works|tutorial|guide|step.by.step)\b", re.IGNORECASE),
    re.compile(r"\b(объясни|опиши|как работает|как .+ устроен|руководство|пошагов)\b", re.IGNORECASE),
    re.compile(r"\b(cover|include|in detail|detailed|comprehensive|from .+ to|principles?)\b", re.IGNORECASE),
    re.compile(r"\b(theory|concept|mechanism|architecture|design|algorithm)\b", re.IGNORECASE),
    re.compile(r"\b(conduct .+ research|research report|write .+ report|make .+ explanation)\b", re.IGNORECASE),
]

# CLARIFY signals: query is internally contradictory or nonsensical
# Detection is done heuristically in _looks_contradictory(), not via regex
_CLARIFY_PATTERNS: list[re.Pattern] = []


def detect_intent(query: str, complexity: QueryComplexity) -> QueryIntent:
    """Detect user intent from query text.

    Intent determines answer FORMAT and DEPTH, not pipeline phases.
    Programmatic — no LLM call.

    Examples:
        "what is kangaroo?"          → FACT
        "best sushi in Alicante?"    → DECISION
        "explain relativity in detail" → LEARN
        "replace a vehicle in a car" → CLARIFY
    """
    query = query.strip()
    if not query:
        return QueryIntent.FACT

    words = query.split()
    word_count = len(words)

    # --- LEARN: complex queries are almost always learn-intent ---
    if complexity == QueryComplexity.COMPLEX:
        return QueryIntent.LEARN

    # --- DECISION: user wants ranked options ---
    decision_score = sum(1 for p in _DECISION_PATTERNS if p.search(query))
    if decision_score >= 1:
        return QueryIntent.DECISION

    # --- LEARN: explicit learn signals even in moderate queries ---
    learn_score = sum(1 for p in _LEARN_PATTERNS if p.search(query))
    if learn_score >= 2:
        return QueryIntent.LEARN
    if learn_score >= 1 and word_count >= 15:
        return QueryIntent.LEARN

    # --- CLARIFY: nonsensical or contradictory queries ---
    # Heuristic: if query has a structure like "X a Y in a Y" or
    # the main verb's object equals the container
    if _looks_contradictory(query):
        return QueryIntent.CLARIFY

    # --- Default: FACT for simple, LEARN for moderate ---
    if complexity == QueryComplexity.SIMPLE:
        return QueryIntent.FACT

    return QueryIntent.LEARN


def _looks_contradictory(query: str) -> bool:
    """Heuristic check for nonsensical queries.

    Catches patterns like "replace a vehicle in a car" where the object
    and container are semantically the same category.
    """
    # Check for "verb a X in a X" pattern with synonym groups
    _SYNONYM_GROUPS = [
        {"car", "vehicle", "automobile", "auto"},
        {"house", "home", "building", "dwelling"},
        {"person", "human", "people", "man", "woman"},
    ]
    words_lower = set(query.lower().split())
    for group in _SYNONYM_GROUPS:
        overlap = words_lower & group
        if len(overlap) >= 2:
            return True
    return False
