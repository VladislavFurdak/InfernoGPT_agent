"""Sectional finalization strategy.

Outline → per-section generation → per-section critic → assembly.
Compensates for 7B model's limited context by generating each section
independently with focused evidence and sub-question decomposition.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from config.settings import settings
from src.evidence_store.schemas import EvidenceItem
from src.llm.client import LLMClient

if TYPE_CHECKING:
    from src.orchestrator.query_empathy import UserBrief
from src.llm.response_parser import extract_json, FinalAnswer, FinalClaim
from src.llm.schemas import (
    COVERAGE_CHECK_SCHEMA,
    OUTLINE_SCHEMA,
    SECTION_CRITIC_SCHEMA,
)
from src.logging_.logger import get_logger
from src.finalizer.common import CLAIMS_SCHEMA
from src.tools.diagram_gen import diagram_gen
from src.tools.python_exec import python_exec
from src.tools.relevance import RelevanceScorer

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Sectional finalization — outline → per-section generation → per-section
# critic → assembly.  Compensates for 7B model's limited context by
# generating each section independently with focused evidence.
# ---------------------------------------------------------------------------


async def _generate_outline(
    llm: LLMClient,
    query: str,
    evidence_summary_text: str,
    technical: bool,
) -> list[dict]:
    """Generate a structured outline for the final answer.

    Returns list of dicts with keys: section_title, description, key_points.
    Raises on failure so caller can fall back.
    """
    tech_hint = (
        "Include sections for: theoretical foundations, key formulas/calculations, "
        "technical specifications, experimental evidence, and practical applications."
        if technical
        else "Include sections for: background/context, key findings, detailed analysis, "
        "implications, and conclusions with sources."
    )

    prompt = (
        f"You are a research report planner. Given the query and evidence summary, "
        f"produce an outline for a comprehensive report.\n\n"
        f"Query: {query}\n\n"
        f"Evidence summary:\n{evidence_summary_text}\n\n"
        f"Generate an outline with {settings.sectional_min_sections}-"
        f"{settings.sectional_max_sections} sections.\n"
        f"Each section must have:\n"
        f"- section_title: clear header text for a ## Markdown header\n"
        f"- description: 1-2 sentences explaining what this section covers\n"
        f"- key_points: 2-4 bullet points of specific facts/topics to include\n\n"
        f"{tech_hint}\n\n"
        f"EXAMPLE response:\n"
        f'{{"title": "Research Report on Topic X", "sections": ['
        f'{{"section_title": "Historical Background", '
        f'"description": "How the field developed from early ideas to modern theory.", '
        f'"key_points": ["Key milestone 1", "Key milestone 2", "Key discovery"]}}, '
        f'{{"section_title": "Core Principles", '
        f'"description": "The main theoretical foundations.", '
        f'"key_points": ["Principle A", "Principle B", "Key formula"]}}'
        f"]}}\n\n"
        f"Return ONLY valid JSON. No other text."
    )

    raw = await llm.generate(
        prompt,
        temperature=0.2,
        max_tokens=settings.sectional_outline_max_tokens,
        num_ctx=settings.sectional_outline_num_ctx,
        json_format=OUTLINE_SCHEMA,
        timeout_override=settings.finalize_timeout_seconds,
    )


    data = extract_json(raw)
    sections = data.get("sections", [])

    if len(sections) < settings.sectional_min_sections:
        raise ValueError(
            f"Outline has {len(sections)} sections, need >= {settings.sectional_min_sections}"
        )

    # Cap at max
    sections = sections[: settings.sectional_max_sections]

    logger.info(
        "sectional_outline_generated",
        section_count=len(sections),
        titles=[s.get("section_title", "?") for s in sections],
    )
    return sections


async def _validate_outline_coverage(
    llm: LLMClient,
    query: str,
    outline: list[dict],
) -> list[dict]:
    """Validate that the outline covers ALL aspects of the user's query.

    Uses the critic model (CPU) to check coverage.  Adds missing sections
    if any are found.  Never blocks — returns original outline on failure.
    """
    # Step 1: programmatic extraction of topics from the query
    # Split on commas, "and", "also", semicolons, periods to get individual topics
    raw_topics = re.split(
        r"[,;.]\s*|\band\b|\balso\b|\bplus\b|\badditionally\b",
        query,
        flags=re.IGNORECASE,
    )
    topics = [t.strip() for t in raw_topics if len(t.strip()) > 3]

    if len(topics) < 2:
        # Query is short / single-topic — skip coverage check
        return outline

    # Step 2: LLM coverage check (critic model, CPU)
    section_list = "\n".join(
        f"  - {s.get('section_title', '?')}: {s.get('description', '')}"
        for s in outline
    )
    topic_list = "\n".join(f"  - {t}" for t in topics)

    coverage_prompt = (
        f"You are a research quality checker. Determine if the report outline "
        f"fully covers the user's query.\n\n"
        f"User's query topics:\n{topic_list}\n\n"
        f"Report outline sections:\n{section_list}\n\n"
        f"For each query topic, determine if it is covered by at least one section.\n\n"
        f"EXAMPLE response:\n"
        f'{{"covered": ["topic A", "topic B"], "missing": ["topic C that has no matching section"]}}\n\n'
        f"Return ONLY valid JSON with keys: covered, missing."
    )

    try:
        messages = [
            {"role": "system", "content": "You are a coverage checker. Return ONLY valid JSON."},
            {"role": "user", "content": coverage_prompt},
        ]
        raw = await llm.step(messages, use_critic=True, schema=COVERAGE_CHECK_SCHEMA)

        from src.llm.response_parser import extract_json
        data = extract_json(raw)
        missing = data.get("missing", [])

        if not missing:
            logger.info("sectional_coverage_ok", covered=len(data.get("covered", [])))
            return outline

        logger.info("sectional_coverage_gaps", missing=missing)

        # Step 3: Add missing topics as new sections
        for topic in missing:
            if len(outline) >= settings.sectional_max_sections:
                break
            outline.append({
                "section_title": topic.strip().title(),
                "description": f"Cover {topic} as requested in the original query.",
                "key_points": [topic.strip()],
            })

        logger.info(
            "sectional_coverage_patched",
            added=len(missing),
            total_sections=len(outline),
        )
        return outline

    except Exception as e:
        logger.warning("sectional_coverage_check_failed", error=str(e))
        return outline  # Non-blocking — return original outline


def _filter_evidence_for_section(
    section_title: str,
    section_description: str,
    scored_evidence: list[tuple[float, EvidenceItem]],
    max_items: int,
) -> list[EvidenceItem]:
    """Filter evidence items relevant to a specific section.

    Uses RelevanceScorer with section title+description as query.
    Evidence items CAN appear in multiple sections (no cross-section dedup).
    """
    scorer = RelevanceScorer(
        f"{section_title} {section_description}",
        threshold=0.08,  # Lower than global 0.10 — section topics are narrower
    )
    all_items = [ev for _, ev in scored_evidence]
    for ev in all_items:
        if ev.claim:
            scorer.add_document(ev.claim)
    scorer.build()

    # Score and sort
    section_scored: list[tuple[float, EvidenceItem]] = []
    for ev in all_items:
        text = ev.claim or ""
        if len(text.strip()) < 20:
            continue
        score = scorer.score_with_url(text, ev.source_url or "")
        section_scored.append((score, ev))

    section_scored.sort(key=lambda x: x[0], reverse=True)

    # Take top items — at least 2 even if below threshold
    result = []
    for score, ev in section_scored[:max_items]:
        result.append(ev)

    if len(result) < 2 and section_scored:
        # Force include top 2 regardless of threshold
        result = [ev for _, ev in section_scored[:2]]

    return result


# ---------------------------------------------------------------------------
# Deterministic helpers for evidence decomposition
# ---------------------------------------------------------------------------


async def _extract_citations(
    llm: LLMClient,
    evidence_items: list[EvidenceItem],
    section_title: str,
) -> list[dict]:
    """Extract citable quotes from evidence items via a short LLM call.

    Uses the research model to identify the most quotable, fact-dense
    sentences — no hardcoded names or topics.
    Returns list of {quote, source_name, source_url}.
    """
    if not evidence_items:
        return []

    # Build compact evidence text for the LLM
    ev_lines = []
    for ev in evidence_items:
        text = (ev.claim or "")[:300]
        url = ev.source_url or ""
        title = ev.source_title or ""
        if not title and url:
            m = re.search(r"https?://(?:www\.)?([^/]+)", url)
            title = m.group(1) if m else ""
        ev_lines.append(f"[{title}]({url}): {text}")
    evidence_block = "\n".join(ev_lines[:10])

    prompt = (
        f"From the evidence below, extract 3-5 sentences that contain SPECIFIC "
        f"facts (numbers, dates, measurements, named entities) relevant to "
        f"'{section_title}'.\n\n"
        f"Evidence:\n{evidence_block}\n\n"
        f"Return a JSON object with a \"citations\" array. Each item has: "
        f"quote, source_name, source_url.\n\n"
        f"EXAMPLE response:\n"
        f'{{"citations": ['
        f'{{"quote": "Clocks on GPS satellites run 38 microseconds per day faster", '
        f'"source_name": "nist.gov", "source_url": "https://www.nist.gov/example"}}, '
        f'{{"quote": "The experiment measured a deflection of 1.75 arcseconds", '
        f'"source_name": "esa.int", "source_url": "https://www.esa.int/example"}}'
        f"]}}\n\n"
        f"Return ONLY valid JSON. No other text."
    )

    try:
        raw = await llm.generate(
            prompt,
            temperature=0.1,
            max_tokens=settings.sectional_section_max_tokens,
            num_ctx=settings.sectional_section_num_ctx,
            json_format=True,
            timeout_override=120,
        )
        from src.llm.response_parser import extract_json
        data = extract_json(raw)

        # Handle both {citations: [...]} and bare [...]
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = data.get("citations", data.get("quotes", data.get("results", [])))
        else:
            items = []

        citations = []
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            quote = item.get("quote", "").strip()
            if len(quote) < 20 or quote[:40].lower() in seen:
                continue
            seen.add(quote[:40].lower())
            citations.append({
                "quote": quote[:200],
                "source_name": item.get("source_name", ""),
                "source_url": item.get("source_url", ""),
            })
        return citations[:6]

    except Exception as e:
        logger.warning("citation_extraction_failed", section=section_title, error=str(e))
        return []


async def _extract_analogies(
    llm: LLMClient,
    evidence_items: list[EvidenceItem],
    section_title: str,
) -> list[str]:
    """Extract or generate analogies for a section via a short LLM call.

    Asks the model to find existing analogies in evidence OR suggest
    a simple analogy if none found.  No hardcoded topic patterns.
    """
    if not evidence_items:
        return []

    ev_text = "\n".join(
        f"- {(ev.claim or '')[:200]}" for ev in evidence_items[:8]
    )

    prompt = (
        f"For a research article section on '{section_title}', "
        f"find 1-2 simple analogies that help a beginner understand the concept.\n\n"
        f"Evidence:\n{ev_text}\n\n"
        f"Rules:\n"
        f"- If the evidence already contains an analogy, extract it exactly.\n"
        f"- If not, suggest a short, clear analogy (1-2 sentences).\n"
        f"- Each analogy must be concrete and visual.\n\n"
        f"Return a JSON object with an \"analogies\" array of strings.\n\n"
        f"EXAMPLE response:\n"
        f'{{"analogies": ['
        f'"Imagine a rubber sheet stretched tight — a heavy ball creates a dip, '
        f'and smaller balls roll toward it.", '
        f'"Think of spacetime like a river — objects in free fall are simply '
        f'carried along by the current."'
        f"]}}\n\n"
        f"Return ONLY valid JSON. No other text."
    )

    try:
        raw = await llm.generate(
            prompt,
            temperature=0.3,
            max_tokens=settings.sectional_section_max_tokens,
            num_ctx=settings.sectional_section_num_ctx,
            json_format=True,
            timeout_override=120,
        )
        from src.llm.response_parser import extract_json
        data = extract_json(raw)

        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = data.get("analogies", data.get("results", []))
        else:
            items = []

        analogies = []
        for item in items:
            if isinstance(item, str) and 20 < len(item) < 300:
                analogies.append(item.strip())
        return analogies[:3]

    except Exception as e:
        logger.warning("analogy_extraction_failed", section=section_title, error=str(e))
        return []


def _build_section_context(
    previous_sections: list[tuple[str, str]],
) -> str:
    """Build a coherence context block from already-generated sections.

    Each entry is (section_title, one-line summary).
    Keeps total under 500 chars for context budget.
    """
    if not previous_sections:
        return ""
    lines = ["Previous sections in this report:"]
    total = 0
    for title, summary in previous_sections:
        line = f"  - {title}: {summary}"
        if total + len(line) > 450:
            break
        lines.append(line)
        total += len(line)
    lines.append(
        "Reference these naturally (e.g., 'as discussed above', "
        "'building on the previous section') for coherence."
    )
    return "\n".join(lines)


def _summarize_section_for_context(section_text: str) -> str:
    """Extract a one-line summary from generated section text.

    Deterministic: takes the first non-header sentence.
    """
    lines = section_text.split("\n")
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # Skip bold-only lines, source lines
        if line.startswith("**Sources") or line.startswith("**Calculated"):
            continue
        # Take first substantial sentence
        sentences = re.split(r"(?<=[.!?])\s+", line)
        for sent in sentences:
            sent = sent.strip()
            if len(sent) > 30:
                return sent[:150]
    return section_text[:100]


# ---------------------------------------------------------------------------
# Sub-question decomposition for section depth
# ---------------------------------------------------------------------------

def _decompose_section_to_subquestions(
    section_title: str,
    section_description: str,
    key_points: list[str],
    technical: bool,
) -> list[str]:
    """Break a section into 2-4 focused sub-questions.

    Deterministic — pattern-based, no LLM. Each sub-question becomes
    a separate generation call, producing ~400-600 chars each.
    This compensates for 7B model's inability to write 1500+ chars coherently.
    """
    subqs: list[str] = []
    combined = f"{section_title} {section_description} {' '.join(key_points)}".lower()

    # Always start with a definition/overview sub-question
    subqs.append(
        f"What is {section_title.lower()} and why is it important? "
        f"Provide a clear definition and its significance."
    )

    # Add sub-questions based on key_points
    for kp in key_points[:3]:
        kp_clean = kp.strip().rstrip(".")
        if len(kp_clean) > 10:
            subqs.append(f"Explain {kp_clean} in detail with specific facts and numbers.")

    # Technical sections get formula/calculation sub-question
    if technical and re.search(r"(formula|equation|calcul|E\s*=|F\s*=)", combined):
        subqs.append(
            f"What are the key formulas for {section_title.lower()}? "
            f"Show each formula in LaTeX and explain each variable with a worked example."
        )

    # Experimental / evidence sections get a verification sub-question
    if re.search(r"(experiment|confirm|observ|test|measur|detect|proof|verif)", combined):
        subqs.append(
            f"What experiments or observations confirmed {section_title.lower()}? "
            f"Include dates, institutions, and specific measurements."
        )

    # Application sections get a concrete example sub-question
    if re.search(r"(applic|gps|real.world|practical|everyday|technolog)", combined):
        subqs.append(
            f"Give concrete real-world examples of {section_title.lower()} "
            f"with specific numbers (e.g., GPS drift, energy output)."
        )

    # History sections get a timeline sub-question
    if re.search(r"(histor|background|origin|develop|evolut|from .* to)", combined):
        subqs.append(
            f"Give a brief timeline of {section_title.lower()} "
            f"with key dates, names, and milestones."
        )

    # Comparison sections get a contrast sub-question
    if re.search(r"(vs|versus|compar|differ|newton.*einstein|classical.*relativ)", combined):
        subqs.append(
            f"What are the specific differences in predictions between "
            f"the two approaches? Give a concrete example where they disagree."
        )

    # Deduplicate and cap
    seen: set[str] = set()
    unique: list[str] = []
    for q in subqs:
        key = q[:40].lower()
        if key not in seen:
            seen.add(key)
            unique.append(q)
    return unique[:4]  # 2-4 sub-questions


async def _answer_subquestion(
    llm: LLMClient,
    sub_question: str,
    section_title: str,
    evidence_block: str,
    citations_block: str,
    analogies_block: str,
    technical: bool,
    coherence_block: str = "",
) -> str:
    """Answer a single sub-question for a section. Returns ~400-600 chars.

    This is the atomic unit of generation — small enough for 7B to handle well.
    """
    tech_fmt = (
        "Include LaTeX formulas ($inline$ and $$block$$) and specific numbers with units.\n"
        if technical else ""
    )

    prompt = (
        f"Answer this question for a research article section on '{section_title}':\n\n"
        f"{coherence_block}"
        f"QUESTION: {sub_question}\n\n"
        f"USE THESE FACTS (cite them INLINE):\n{evidence_block}\n\n"
        f"{citations_block}"
        f"{analogies_block}"
        f"REQUIREMENTS:\n"
        f"- Write 400-600 characters of factual Markdown text\n"
        f"- Start with the direct answer in the FIRST sentence. No generic introductions.\n"
        f"- Include specific facts, numbers, and dates from the evidence\n"
        f"- Cite sources INLINE: 'NIST states that...' or 'According to OpenStax, ...'\n"
        f"  Do NOT use [3] or [4] style references.\n"
        f"- Use **bold** for key terms\n"
        f"{tech_fmt}"
        f"- Go simple first, then add depth (beginner → advanced)\n"
        f"- Be precise and detailed, not vague or generic\n"
        f"- Do NOT repeat the question.\n\n"
        f"Write ONLY the answer text:"
    )

    raw = await llm.generate(
        prompt,
        temperature=0.25,
        max_tokens=settings.sectional_section_max_tokens,
        num_ctx=settings.sectional_section_num_ctx,
        repeat_penalty=1.1,
        json_format=False,
        timeout_override=settings.finalize_timeout_seconds,
    )
    return raw.strip()


async def _generate_section(
    llm: LLMClient,
    query: str,
    section_title: str,
    section_description: str,
    key_points: list[str],
    evidence_items: list[EvidenceItem],
    section_index: int,
    total_sections: int,
    technical: bool,
    feedback: str | None = None,
    previous_sections: list[tuple[str, str]] | None = None,
    user_brief: "UserBrief | None" = None,
) -> str:
    """Generate section text using plan-driven approach.

    Strategy:
    1. Build a detailed subsection plan from key_points (deterministic)
    2. ONE LLM call — prompt contains the plan as numbered outline,
       model writes text following the plan point by point
    3. Post-processing strips filler and deduplicates

    Each plan point → ~200-400 chars of unique content.
    6-8 plan points → 1500-2500 chars total per section.
    """
    # --- Step 1: Build subsection plan (deterministic, no LLM) ---
    plan_points = _build_section_plan(
        section_title, section_description, key_points, technical,
    )

    # --- Step 2: Format evidence ---
    # Include verbatim excerpts alongside the summary claim so the model can
    # reproduce exact phrasing, numbers, and code snippets the claim refers
    # to. The claim extractor puts the grounding quote into excerpt_summary
    # — without this the finalizer only sees paraphrased summaries.
    ev_lines = []
    for ev in evidence_items:
        line = f"- {ev.claim[:250]}"
        if ev.source_url:
            m = re.search(r"https?://(?:www\.)?([^/]+)", ev.source_url)
            domain = m.group(1) if m else ev.source_url
            line += f" (source: {domain})"
        if ev.excerpt_summary and ev.excerpt_summary.strip() not in ev.claim:
            quote = ev.excerpt_summary.strip()[:600]
            line += f"\n    verbatim: {quote}"
        ev_lines.append(line)
    evidence_block = "\n".join(ev_lines) if ev_lines else "(no evidence)"

    # --- Step 3: Build prompt with plan ---
    plan_block = "\n".join(
        f"{i+1}. {point}" for i, point in enumerate(plan_points)
    )

    tech_line = ""
    if technical:
        tech_line = (
            "Include formulas in LaTeX ($E=mc^2$), show numerical examples "
            "with substituted values where relevant.\n"
        )

    coherence = ""
    if previous_sections:
        prev = previous_sections[-1]
        coherence = f"Previous section was \"{prev[0]}\". Connect naturally.\n"

    # User brief: the empathy step's reading of what the human wants. When
    # present, it tells the writer what shape the answer should take, what
    # must appear, and what failure modes to avoid. Blank string when the
    # brief is unavailable — writer then falls back to generic defaults.
    brief_block = ""
    if user_brief is not None:
        brief_block = (
            "USER BRIEF — calibrate tone and content to match:\n"
            f"{user_brief.render_for_prompt()}\n\n"
        )

    chars_per_point = 300
    target_chars = len(plan_points) * chars_per_point

    prompt = (
        f"Write section \"{section_title}\" for a research report.\n\n"
        f"QUERY: {query[:200]}\n\n"
        f"{brief_block}"
        f"PLAN — write one paragraph (200-400 chars) for each point:\n"
        f"{plan_block}\n\n"
        f"EVIDENCE:\n{evidence_block}\n\n"
        f"{tech_line}"
        f"{coherence}"
        f"RULES:\n"
        f"- Start with: ## {section_title}\n"
        f"- Follow the plan above point by point, in order\n"
        f"- Each point becomes one paragraph with specific facts from evidence\n"
        f"- Cite sources naturally: 'According to NIST, ...', 'Wikipedia notes that...'\n"
        f"- Total target: ~{target_chars} characters\n"
        f"- Do NOT add summaries, conclusions, or meta-commentary\n"
        f"- Do NOT repeat any paragraph or idea (and do NOT reuse the same analogy in multiple sections)\n"
        f"- Do NOT add numbered references like [1] [2] [3]\n"
        f"- Do NOT write evidence IDs in the section in ANY form — no ``[ev_xxx]``, ``(ev_xxx)``, ``(evidence: ev_xxx)``, ``[evidence ev_xxx]``, nor bare ``ev_xxx``. Attribute by source NAME (e.g. 'per Microsoft Learn', 'according to RFC 8446'), never by ID.\n"
        f"- Write ONLY the section content, nothing else\n"
        f"- CODE: if any `verbatim:` line in EVIDENCE contains code (function signatures, class declarations, config blocks, CLI commands, syntax examples), reproduce the most relevant ONE as a fenced code block (```) near the paragraph that describes it. Preserve whitespace exactly. Prefer showing code over describing it in prose.\n"
        f"- LIST: whenever the content is an ENUMERATION — a set of items, features, differences, steps, options, removed/added things, cipher suites, flags, sections of a spec — render it as a Markdown bullet or numbered list, NOT as a prose paragraph that strings commas together. One bullet per item. Only use prose for connective context around the list.\n"
        f"- NUMERIC CLAIMS: any specific quantitative figure (percentages, multipliers like '10x faster', benchmark numbers, memory overhead ratios, latency figures) MUST appear in EVIDENCE from a primary / official source (vendor docs, RFC, standards body, peer-reviewed paper) OR be corroborated by at least two independent non-primary sources. If the only grounding is a single third-party blog post, OMIT the figure entirely — do not restate it as a universal fact, and do not hedge it with weasel words. Prose-level statements (e.g. 'async methods introduce overhead') are fine without exact numbers.\n"
    )

    if feedback:
        prompt += f"\nFix these issues:\n{feedback}\n"

    # --- Step 4: Generate ---
    text = await llm.generate(
        prompt,
        temperature=0.3,
        max_tokens=settings.sectional_section_max_tokens,
        num_ctx=settings.sectional_section_num_ctx,
        repeat_penalty=1.15,
        json_format=False,
        timeout_override=settings.finalize_timeout_seconds,
    )
    text = text.strip()

    # --- Step 5: Post-processing ---
    text = _strip_meta_commentary(text)
    text = _deduplicate_paragraphs(text)

    # Guarantee ## header
    if not text.startswith("## "):
        text = f"## {section_title}\n\n{text}"

    if len(text) < 100:
        raise ValueError(f"Section '{section_title}' too short: {len(text)} chars")

    logger.info(
        "sectional_section_generated",
        section=section_index + 1,
        title=section_title,
        chars=len(text),
        plan_points=len(plan_points),
    )
    return text


def _build_section_plan(
    title: str,
    description: str,
    key_points: list[str],
    technical: bool,
) -> list[str]:
    """Build a detailed subsection plan from key_points.

    Deterministic — no LLM call. Expands each key_point into a specific
    writing instruction. If key_points are too few, adds standard points
    based on the section title.

    Returns 4-8 plan points, each is a concrete writing instruction.
    """
    plan: list[str] = []

    # Start with key_points from outline, make each a concrete instruction
    for kp in key_points:
        kp_clean = kp.strip().rstrip(".")
        if len(kp_clean) > 10:
            plan.append(f"Explain: {kp_clean}. Use specific facts and numbers from evidence.")

    # If too few points, add standard ones based on context
    if len(plan) < 3:
        plan.append(f"Define the core concept of {title.lower()} in simple terms.")
        plan.append(f"Give a concrete example or analogy to illustrate {title.lower()}.")

    if technical and not any("formula" in p.lower() for p in plan):
        plan.append("Include the key formula(s) with explanation of each variable.")
        plan.append("Show a numerical example: substitute real values and calculate the result.")

    if not any("example" in p.lower() or "analogy" in p.lower() for p in plan):
        plan.append(f"Provide a real-world example or intuitive analogy for {title.lower()}.")

    # Cap at 8 points
    return plan[:8]


# ---------------------------------------------------------------------------
# Post-processing helpers
# ---------------------------------------------------------------------------

# Patterns that match meta-commentary filler from 7B models
_META_PATTERNS = [
    re.compile(r"^.*(?:the response|this response|this section|this answer)\s+(?:is written|provides|concludes|also includes|ensures).*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^.*(?:in summary|in conclusion),?\s+this (?:response|section|answer).*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^.*(?:the (?:inclusion|use) of|by including).*(?:ensures|helps to illustrate).*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*\*\*\s*$", re.MULTILINE),  # lone ** markers
    re.compile(r"(?:\s*\[\d+\]){3,}", re.MULTILINE),  # numbered reference spam [3] [4] [5]...
    re.compile(r"^Sources:.*$", re.IGNORECASE | re.MULTILINE),  # inline Sources: lines
]


def _strip_meta_commentary(text: str) -> str:
    """Remove self-referential filler paragraphs generated by 7B models."""
    for pattern in _META_PATTERNS:
        text = pattern.sub("", text)
    # Clean up multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _deduplicate_paragraphs(text: str) -> str:
    """Remove paragraphs that are exact or near-exact duplicates."""
    paragraphs = text.split("\n\n")
    seen: set[str] = set()
    unique: list[str] = []
    for p in paragraphs:
        # Normalize for comparison: lowercase, strip whitespace, first 80 chars
        key = p.strip().lower()[:80]
        if not key:
            continue
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)
    return "\n\n".join(unique)


async def _critique_section(
    llm: LLMClient,
    query: str,
    section_title: str,
    section_text: str,
    evidence_items: list[EvidenceItem],
) -> tuple[bool, str]:
    """Per-section adversarial review using critic model (CPU).

    Returns (passed, feedback).  feedback is concatenated issue descriptions.
    On failure returns (True, "") — conservative, don't block.
    """
    ev_block = "\n".join(
        f"- {ev.claim[:150]} [conf={ev.confidence}]"
        for ev in evidence_items
    )

    user_content = (
        f"## Original Query\n{query}\n\n"
        f"## Section: {section_title}\n{section_text}\n\n"
        f"## Evidence for this section\n{ev_block}\n\n"
        f"Review this section for:\n"
        f"1. Factual accuracy: are claims supported by the evidence?\n"
        f"2. Contradictions with evidence\n"
        f"3. Missing key facts that ARE in the evidence but NOT in the section\n"
        f"4. Unsupported claims (stated as fact but no evidence)\n\n"
        f"Return JSON with: passed (bool), issues (list), suggestions (string)."
    )

    try:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a factual accuracy critic. Review the section against "
                    "the provided evidence. Focus ONLY on factual errors, contradictions, "
                    "and unsupported claims. Ignore style, formatting, and opinions. "
                    "Return ONLY valid JSON."
                ),
            },
            {"role": "user", "content": user_content},
        ]
        raw = await llm.step(messages, use_critic=True, schema=SECTION_CRITIC_SCHEMA)

        from src.llm.response_parser import extract_json
        data = extract_json(raw)

        passed = data.get("passed", True)
        issues = data.get("issues", [])
        major_issues = [i for i in issues if i.get("severity") == "major"]

        feedback_parts = []
        for issue in major_issues:
            desc = issue.get("description", "")
            if desc:
                feedback_parts.append(desc)

        suggestions = data.get("suggestions", "")
        if suggestions and not passed:
            feedback_parts.append(suggestions)

        feedback = "; ".join(feedback_parts)

        logger.info(
            "sectional_critic_done",
            section=section_title,
            passed=passed,
            issues=len(issues),
            major=len(major_issues),
        )
        return passed, feedback

    except Exception as e:
        logger.warning("sectional_critic_failed", section=section_title, error=str(e))
        return True, ""  # Conservative: don't block on failure


# ---------------------------------------------------------------------------
# Per-section enrichment: code execution and diagram generation
# ---------------------------------------------------------------------------

# Patterns that suggest a section needs code execution (calculations, formulas)
_CODE_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(calculat|comput|formula|equation|deriv|numerical)\b", re.IGNORECASE),
    re.compile(r"\b(рассчит|вычисл|формул|уравнен|числен)\b", re.IGNORECASE),
    re.compile(r"\$[^$]+\$", re.IGNORECASE),  # LaTeX formulas in text
    re.compile(r"\b(E\s*=\s*mc|F\s*=\s*ma|PV\s*=\s*nRT)\b", re.IGNORECASE),
    re.compile(r"\b(step.by.step|substitut|plug.in|given.values?)\b", re.IGNORECASE),
    re.compile(r"\b(verify|validate|check.the.math|prove)\b", re.IGNORECASE),
]

# Patterns that suggest a section needs a diagram
_DIAGRAM_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(diagram|schematic|flowchart|architecture|pipeline)\b", re.IGNORECASE),
    re.compile(r"\b(схема|диаграмма|архитектур|поток|процесс)\b", re.IGNORECASE),
    re.compile(r"\b(relationship|interaction|hierarchy|structure|flow)\b", re.IGNORECASE),
    re.compile(r"\b(comparison|timeline|lifecycle|state.machine|workflow)\b", re.IGNORECASE),
    re.compile(r"\b(curvature|bending|orbit|trajectory|spacetime)\b", re.IGNORECASE),
    re.compile(r"\b(system|component|layer|module|overview)\b", re.IGNORECASE),
]


def _section_needs_code(
    section_title: str,
    section_description: str,
    key_points: list[str],
    section_text: str,
) -> str | None:
    """Check if a section would benefit from code execution.

    Returns a task description for python_exec, or None.
    """
    combined = f"{section_title} {section_description} {' '.join(key_points)} {section_text}"
    matches = sum(1 for p in _CODE_PATTERNS if p.search(combined))
    if matches < 2:
        return None

    # Build a task description for python_exec
    return (
        f"For a research report section titled '{section_title}': "
        f"{section_description}. "
        f"Calculate and verify the key numerical values mentioned. "
        f"Show step-by-step calculations with units. "
        f"Print results in a clear format."
    )


def _section_needs_diagram(
    section_title: str,
    section_description: str,
    key_points: list[str],
    section_text: str,
) -> dict | None:
    """Check if a section would benefit from a diagram.

    Returns arguments dict for diagram_gen, or None.
    """
    combined = f"{section_title} {section_description} {' '.join(key_points)} {section_text}"
    matches = sum(1 for p in _DIAGRAM_PATTERNS if p.search(combined))
    if matches < 2:
        return None

    return {
        "goal": (
            f"Create a diagram for the section '{section_title}': "
            f"{section_description}"
        ),
        "context": f"Part of a research report. Key points: {', '.join(key_points[:3])}",
        "output_format": "svg",
        "allow_assumptions": True,
    }


async def _enrich_section(
    section_text: str,
    section_title: str,
    section_description: str,
    key_points: list[str],
) -> str:
    """Enrich a section with code execution results and/or diagrams.

    Appends calculation results or diagram references to the section text.
    Non-blocking: failures are logged but don't affect the section.
    """
    enrichments: list[str] = []

    # Check if code execution would help
    code_task = _section_needs_code(
        section_title, section_description, key_points, section_text,
    )
    if code_task:
        try:
            result = await python_exec({"task": code_task})
            if result.success and result.data:
                stdout = result.data.get("stdout", "")
                if stdout and len(stdout.strip()) > 10:
                    enrichments.append(
                        f"\n\n**Calculated Values:**\n```\n{stdout.strip()}\n```"
                    )
                    logger.info(
                        "sectional_code_enrichment",
                        section=section_title,
                        output_chars=len(stdout),
                    )
        except Exception as e:
            logger.warning(
                "sectional_code_enrichment_failed",
                section=section_title,
                error=str(e),
            )

    # Check if a diagram would help
    diagram_args = _section_needs_diagram(
        section_title, section_description, key_points, section_text,
    )
    if diagram_args:
        try:
            result = await diagram_gen(diagram_args)
            if result.success and result.data:
                file_path = result.data.get("file_path", "")
                title = result.data.get("title", "Diagram")
                mermaid_code = result.data.get("mermaid_code", "")
                if mermaid_code:
                    enrichments.append(
                        f"\n\n**{title}:**\n```mermaid\n{mermaid_code}\n```"
                    )
                    if file_path:
                        enrichments.append(f"\n*Rendered diagram: {file_path}*")
                    logger.info(
                        "sectional_diagram_enrichment",
                        section=section_title,
                        diagram_type=result.data.get("diagram_type", "?"),
                    )
        except Exception as e:
            logger.warning(
                "sectional_diagram_enrichment_failed",
                section=section_title,
                error=str(e),
            )

    if enrichments:
        return section_text + "".join(enrichments)
    return section_text


async def sectional_finalize(
    llm: LLMClient,
    query: str,
    evidence_text: str,
    scored_evidence: list[tuple[float, EvidenceItem]],
    technical: bool,
    num_ctx: int,
    finalize_timeout: int,
    user_brief: "UserBrief | None" = None,
) -> FinalAnswer:
    """Orchestrate section-by-section finalization.

    Phase 1: Generate outline + validate coverage
    Phase 2: Generate each section with filtered evidence + per-section critic
    Phase 3: Assemble all sections
    Phase 4: Extract claims (reuse existing claims extraction)
    """
    # --- Phase 1: Outline + Coverage ---
    # Build compact evidence summary for outline generation
    summary_lines = []
    total_chars = 0
    for _, ev in scored_evidence[:30]:
        line = ev.claim[:120] if ev.claim else ""
        if not line:
            continue
        if total_chars + len(line) > 4000:
            break
        summary_lines.append(f"- {line}")
        total_chars += len(line)
    evidence_summary_text = "\n".join(summary_lines)

    outline = await _generate_outline(llm, query, evidence_summary_text, technical)
    outline = await _validate_outline_coverage(llm, query, outline)

    total_sections = len(outline)
    logger.info("sectional_phase1_done", sections=total_sections)

    # --- Phase 2: Per-section generation + critic ---
    sections_text: list[str] = []
    # Track previous section summaries for cross-section coherence
    previous_sections: list[tuple[str, str]] = []
    failed_count = 0

    for i, section in enumerate(outline):
        title = section.get("section_title", f"Section {i + 1}")
        description = section.get("description", "")
        key_points = section.get("key_points", [])

        try:
            # Filter evidence for this section
            section_evidence = _filter_evidence_for_section(
                title, description,
                scored_evidence, settings.sectional_evidence_per_section,
            )

            # Generate section text (with sub-question decomposition + coherence)
            text = await _generate_section(
                llm, query, title, description, key_points,
                section_evidence, i, total_sections, technical,
                previous_sections=previous_sections,
                user_brief=user_brief,
            )

            # Section critic temporarily disabled — doubles LLM calls
            # and 7B critic returns placeholder JSON, blocking finalization.
            # TODO: re-enable when critic prompt is calibrated.
            # passed, feedback = await _critique_section(
            #     llm, query, title, text, section_evidence,
            # )
            # if not passed and feedback:
            #     text = await _generate_section(...)

            # Enrichment (code exec / diagrams) temporarily disabled —
            # Docker sandbox not available on server, causes hangs.
            # TODO: re-enable when sandbox is deployed.
            # text = await _enrich_section(text, title, description, key_points)

            sections_text.append(text)

            # Track for coherence in subsequent sections
            summary = _summarize_section_for_context(text)
            previous_sections.append((title, summary))

        except Exception as e:
            logger.warning("sectional_section_failed", section=i + 1, error=str(e))
            # Placeholder fallback
            sections_text.append(f"## {title}\n\n{description}\n")
            failed_count += 1

    # Abort if too many failures
    if failed_count > total_sections / 2:
        raise ValueError(
            f"Sectional finalize: {failed_count}/{total_sections} sections failed"
        )

    # --- Phase 3: Assembly + References ---
    full_text = "\n\n".join(sections_text)

    # Strip numbered reference spam: [3] [4] [5] ... [200]
    full_text = re.sub(r"(\s*\[\d+\]){3,}", "", full_text)

    # Build consolidated references block from all evidence URLs
    all_sources: list[str] = []
    seen_urls: set[str] = set()
    for _, ev in scored_evidence:
        if ev.source_url and ev.source_url not in seen_urls:
            seen_urls.add(ev.source_url)
            title = getattr(ev, "source_title", "") or ""
            m = re.search(r"https?://(?:www\.)?([^/]+)", ev.source_url)
            domain = m.group(1) if m else ev.source_url
            display = title[:80] if title and title != domain else domain
            all_sources.append(f"- [{display}]({ev.source_url})")
    if all_sources:
        full_text += "\n\n---\n\n## References\n\n" + "\n".join(all_sources[:20])

    # Final cleanup: strip per-section Sources footers (now redundant)
    full_text = re.sub(r"\n\n\*\*Sources:\*\*\n(?:- \[.*?\]\(.*?\)\n?)+", "", full_text)

    logger.info(
        "sectional_phase3_assembled",
        total_chars=len(full_text),
        sections=len(sections_text),
        failed=failed_count,
        references=len(all_sources),
    )

    # --- Phase 4: Extract claims ---
    claims_prompt = (
        f"You are a research claim extractor. Analyze the following research report "
        f"and extract structured claims.\n\n"
        f"Query: {query}\n\n"
        f"Evidence available:\n{evidence_text[:8000]}\n\n"
        f"Report to analyze:\n{full_text[:8000]}\n\n"
        f"Extract 5-10 key claims from the report. For each claim:\n"
        f"- statement: the factual claim from the report\n"
        f"- evidence_ids: list of evidence IDs that support this claim\n"
        f"- claim_type: OBSERVED (from evidence), INFERRED, or ESTIMATED\n"
        f"- confidence: 0.0 to 1.0\n\n"
        f"Also provide overall_confidence (0-1) and a list of caveats.\n\n"
        f"Return ONLY valid JSON."
    )
    try:
        raw_claims = await llm.generate(
            claims_prompt,
            temperature=0.2,
            max_tokens=4096,
            repeat_penalty=1.02,
            json_format=CLAIMS_SCHEMA,
            num_ctx=num_ctx,
            timeout_override=finalize_timeout,
        )
        from src.llm.response_parser import extract_json
        claims_data = extract_json(raw_claims)
        claims = [
            FinalClaim(
                statement=c.get("statement", ""),
                evidence_ids=c.get("evidence_ids", []),
                claim_type=c.get("claim_type", "UNKNOWN").upper(),
                confidence=c.get("confidence", 0.5),
            )
            for c in claims_data.get("claims", [])
        ]
        overall_confidence = claims_data.get("overall_confidence", 0.5)
        caveats = claims_data.get("caveats", [])
    except Exception as e:
        logger.warning("sectional_claims_failed", error=str(e))
        claims = []
        overall_confidence = 0.5
        caveats = [f"Claims extraction failed: {e}"]

    logger.info("sectional_finalize_done", claims=len(claims), chars=len(full_text))

    return FinalAnswer(
        answer_text=full_text,
        claims=claims,
        overall_confidence=overall_confidence,
        caveats=caveats,
    )

