"""Query expansion using YAKE keyword extraction + topic decomposition.

Generates diverse, focused search queries from user prompts.
Long prompts are decomposed into key topics via NLP extraction,
then expanded into targeted sub-topic search queries.
"""

from __future__ import annotations

import re

import yake

from src.logging_.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Typo correction
# ---------------------------------------------------------------------------

_TYPO_CORRECTIONS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\balgh?or[iy]th?ms?\b", re.IGNORECASE), "algorithm"),
    (re.compile(r"\bequasions?\b", re.IGNORECASE), "equation"),
    (re.compile(r"\bcalcul[ae]te\b", re.IGNORECASE), "calculate"),
    (re.compile(r"\barchitec?ture?\b", re.IGNORECASE), "architecture"),
    (re.compile(r"\btemper[ae]ture?\b", re.IGNORECASE), "temperature"),
    (re.compile(r"\bspecif[ie]cat?ions?\b", re.IGNORECASE), "specification"),
    (re.compile(r"\bengine?er?ing\b", re.IGNORECASE), "engineering"),
    (re.compile(r"\bschem[ae]tic\b", re.IGNORECASE), "schematic"),
    (re.compile(r"\bprotoc[oa]l\b", re.IGNORECASE), "protocol"),
    (re.compile(r"\bpreformance\b", re.IGNORECASE), "performance"),
    (re.compile(r"\bimplemention\b", re.IGNORECASE), "implementation"),
    (re.compile(r"\bcomparision\b", re.IGNORECASE), "comparison"),
    (re.compile(r"\boptimzation\b", re.IGNORECASE), "optimization"),
    (re.compile(r"\befficeint\b", re.IGNORECASE), "efficient"),
    (re.compile(r"\brecursiv\b", re.IGNORECASE), "recursive"),
]


def correct_typos(text: str) -> str:
    """Apply common typo corrections to text."""
    for pattern, replacement in _TYPO_CORRECTIONS:
        text = pattern.sub(replacement, text)
    return text


# ---------------------------------------------------------------------------
# Topic extraction — extract concrete topics/concepts from long prompts
# ---------------------------------------------------------------------------

# Filler/instruction words that shouldn't appear in search queries
_FILLER = {
    "provide", "include", "cover", "explain", "describe", "make", "give",
    "write", "create", "understand", "suitable", "detailed", "complete",
    "well-structured", "easy-to-understand", "clear", "comprehensive",
    "recommended", "important", "enough", "further", "detail", "explanation",
    "information", "example", "examples", "simple", "analogies", "beginner",
    "advanced", "study", "articles", "books", "sources", "research",
    "also", "both", "such", "main", "key", "real-world", "modern",
    "well", "structured", "easy", "need", "want", "please", "help",
    "good", "best", "great", "new", "full", "like", "way", "thing",
    "sure", "just", "really", "very", "much", "most", "some", "many",
}


def _extract_topic_phrases(text: str) -> list[str]:
    """Extract concrete topic phrases from text using multiple strategies.

    Strategy 1: Extract noun-phrase-like chunks between commas/conjunctions
    Strategy 2: YAKE on cleaned text
    Strategy 3: Named entity patterns (capitalized words)

    Returns deduplicated list of topic phrases.
    """
    topics: list[str] = []
    seen: set[str] = set()

    def _add(phrase: str) -> None:
        p = phrase.strip().strip(".,;:!?()\"'")
        if len(p) > 4 and p.lower() not in seen:
            # Check if it's mostly filler
            words = p.lower().split()
            filler_count = sum(1 for w in words if w in _FILLER)
            if filler_count <= len(words) * 0.4:
                seen.add(p.lower())
                topics.append(p)

    # Strategy 1: Extract phrases between delimiters that look like topics
    # "such as X, Y, and Z" / "including X, Y" / "for example X, Y"
    for pattern in [
        r"such as\s+(.+?)(?:\.|$)",
        r"(?:including|like|for example)\s+(.+?)(?:\.|$)",
        r"(?:the concept of|the idea of|the theory of)\s+(.+?)(?:\.|,|$)",
    ]:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            chunk = match.group(1)
            # Split on commas and "and"
            parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", chunk)
            for part in parts:
                _add(part.strip())

    # Strategy 2: Extract parenthetical examples "(for example GPS, astrophysics)"
    for match in re.finditer(r"\(([^)]+)\)", text):
        inner = match.group(1)
        inner = re.sub(r"^for example\s*", "", inner, flags=re.IGNORECASE)
        for part in re.split(r",\s*(?:and\s+)?|\s+and\s+", inner):
            _add(part.strip())

    # Strategy 3: Extract capitalized named entities
    for match in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:'s)?)\b", text):
        entity = match.group(1)
        if entity not in {"The", "This", "That", "These", "Also", "Include", "Cover",
                          "Provide", "Make", "Explain"}:
            _add(entity)

    # Strategy 4: YAKE on the full text for additional keyphrases
    try:
        has_cyrillic = bool(re.search(r'[а-яА-ЯёЁ]', text))
        lang = "ru" if has_cyrillic else "en"
        kw_extractor = yake.KeywordExtractor(
            lan=lang, n=3, top=15, dedupLim=0.5, windowsSize=2,
        )
        for kw, _score in kw_extractor.extract_keywords(text):
            _add(kw)
    except Exception:
        pass

    return topics


# ---------------------------------------------------------------------------
# Main expand_query function
# ---------------------------------------------------------------------------

def expand_query(query: str, count: int = 5, already_searched: list[str] | None = None) -> list[str]:
    """Generate diverse, focused search queries from a user prompt.

    For short queries (<= 10 words): simple template expansion.
    For long queries: extract concrete topics/concepts, then build
    targeted search queries for each aspect.

    Returns list of unique query variations.
    """
    query = correct_typos(query)

    already = set()
    if already_searched:
        already = {q.strip().lower() for q in already_searched}

    words = query.split()
    if len(words) <= 10:
        return _expand_short_query(query, count, already)

    # Extract the main subject (first significant noun phrase)
    main_subject = _extract_main_subject(query)

    # Extract topic phrases via NLP
    topic_phrases = _extract_topic_phrases(query)

    logger.info(
        "query_expansion",
        main_subject=main_subject,
        topics_found=len(topic_phrases),
        topics=topic_phrases[:10],
    )

    variations: list[str] = []

    def _add(q: str) -> bool:
        q = q.strip()
        if q.lower() not in already and len(q) > 5:
            already.add(q.lower())
            variations.append(q)
            return True
        return False

    # 1. Main subject query (most important)
    if main_subject:
        _add(main_subject)

    # 2. Topic-specific queries — combine subject + each topic
    for topic in topic_phrases:
        if len(variations) >= count:
            break
        # Skip if topic is basically the same as main subject
        if main_subject and topic.lower() in main_subject.lower():
            continue
        # If topic is short, combine with subject for context
        if main_subject and len(topic.split()) <= 3:
            _add(f"{main_subject} {topic}")
        else:
            _add(topic)

    # 3. If still not enough, use template expansion on topics
    for topic in topic_phrases:
        if len(variations) >= count:
            break
        _add(f"{topic} explained")

    # 4. Fallback: use topic phrases directly
    for topic in topic_phrases:
        if len(variations) >= count:
            break
        _add(topic)

    return variations[:count]


def _extract_main_subject(query: str) -> str:
    """Extract the main subject/entity from a query.

    For "Explain Einstein's theory of relativity..." → "Einstein's theory of relativity"
    For "How to build a nuclear reactor?" → "nuclear reactor"
    """
    # Try "What is X" / "Who is X" pattern
    m = re.search(
        r"(?:what|who)\s+is\s+(.+?)(?:\?|\s+and\s+how|\.|$)",
        query, re.IGNORECASE,
    )
    if m:
        subj = m.group(1).strip()
        words = subj.split()
        return " ".join(words[:5])

    # Try to find "X's theory/concept/idea of Y" pattern
    m = re.search(
        r"(\w+(?:'s)?)\s+(theory|concept|idea|principle|law|equation|method|approach)"
        r"(?:\s+of\s+(\w[\w\s]{0,30}?))?(?:\.|,|\s+(?:Cover|Include|Also|Explain))",
        query, re.IGNORECASE,
    )
    if m:
        subj = f"{m.group(1)} {m.group(2)}"
        if m.group(3):
            subj += f" of {m.group(3).strip()}"
        return subj

    # Try "build/create/make a X" pattern
    m = re.search(
        r"(?:build|create|make|construct|design|implement)\s+(?:a\s+|an\s+|the\s+)?(.+?)(?:\?|\.|,|\s+(?:at|in|on|from|with|for)\s)",
        query, re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()

    # Try "about X" pattern
    m = re.search(r"about\s+(.+?)(?:\.|,|$)", query, re.IGNORECASE)
    if m:
        about = m.group(1).strip()
        words = about.split()
        return " ".join(words[:6])

    # Try "explanation/overview/analysis of X" pattern
    m = re.search(
        r"(?:explanation|overview|analysis|description|summary)\s+of\s+(.+?)(?:\.|,|$)",
        query, re.IGNORECASE,
    )
    if m:
        subj = m.group(1).strip()
        words = subj.split()
        return " ".join(words[:6])

    # Fallback: extract first capitalized multi-word entity
    m = re.search(r"\b([A-Z]\w+(?:\s+[A-Z]\w+)+(?:'s)?)\b", query)
    if m:
        return m.group(1)

    # Last resort: YAKE top-1 keyphrase
    try:
        kw = yake.KeywordExtractor(n=3, top=1, dedupLim=0.5)
        results = kw.extract_keywords(query)
        if results:
            return results[0][0]
    except Exception:
        pass

    return ""


def _expand_short_query(query: str, count: int, already: set[str]) -> list[str]:
    """Expand a short query (<= 10 words) using simple templates."""
    already.add(query.strip().lower())
    variations: list[str] = []

    core = re.sub(
        r"^(how|what|why|when|where|who|which|can|does|is|are|do)\s+(to\s+|about\s+|is\s+)?",
        "", query, flags=re.IGNORECASE,
    ).strip().rstrip("?")

    templates = [
        query,     # original first
        core,
        f"{core} explained",
        f"what is {core}",
        f"{core} overview",
        f"{core} history background",
        f"{core} applications",
    ]

    for t in templates:
        if t.strip().lower() not in already and len(t.strip()) > 3:
            already.add(t.strip().lower())
            variations.append(t)
            if len(variations) >= count:
                break

    return variations
