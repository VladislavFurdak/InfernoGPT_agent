"""Evidence gathering mixin — parallel search, fetch, and evidence saving."""

from __future__ import annotations

import asyncio
import re
from typing import Any
from urllib.parse import urlparse

from config.settings import settings
from src.evidence_store.repository import EvidenceRepository
from src.evidence_store.schemas import EvidenceCreate
from src.logging_.logger import get_logger
from src.orchestrator.session import Session
from src.tools.registry import ToolRegistry, ToolResult
from src.tools.relevance import RelevanceScorer

logger = get_logger(__name__)

# Video platform URL filter — these domains return no useful text via Zyte
_SKIP_FETCH_DOMAINS = {
    "youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be",
    "vimeo.com", "dailymotion.com",
    "tiktok.com", "www.tiktok.com",
    "twitch.tv", "www.twitch.tv",
    "rumble.com",
}

def _should_skip_url(url: str) -> bool:
    """Return True if URL is from a domain that yields no useful text content."""
    try:
        from urllib.parse import urlparse
        host = (urlparse(url).hostname or "").lower()
        return host in _SKIP_FETCH_DOMAINS
    except Exception:
        return False


def _is_junk_search_result(url: str, snippet: str, scorer: RelevanceScorer | None = None) -> bool:
    """Check if search result is irrelevant using semantic relevance scoring.

    If scorer is provided, uses TF-IDF keyword overlap.
    Otherwise falls back to basic heuristic (very short text only).
    """
    if scorer:
        score = scorer.score_with_url(snippet, url)
        return score < scorer.threshold
    # Fallback: only reject extremely short/empty snippets
    return len(snippet.strip()) < 20


# ---------------------------------------------------------------------------
# Retry templates — used when the LLM produces unparseable output
# ---------------------------------------------------------------------------

_RETRY_TEMPLATES: dict[str, str] = {
    "INTAKE": (
        'You are a research agent. Analyze this query and fill in the JSON.\n\n'
        'Query: {query}\n\n'
        'Fill in and return ONLY the JSON:\n'
        '{{"phase": "INTAKE", "goal": "FILL: analyze the query", "reasoning_summary": "FILL: is this simple or complex?", '
        '"tool_request": null, "confidence": 0.2, "done": true, "transition_to": "PLAN", "hypotheses": ["FILL"]}}'
    ),
    "PLAN": (
        'You are a research agent. Create a plan for this query.\n\n'
        'Query: {query}\n\n'
        'Fill in and return ONLY the JSON:\n'
        '{{"phase": "PLAN", "goal": "FILL: plan research", "reasoning_summary": "FILL: research strategy", '
        '"tool_request": null, "confidence": 0.3, "done": true, "transition_to": "EVIDENCE_GATHERING", "hypotheses": ["FILL"]}}'
    ),
    "EVIDENCE_GATHERING": (
        'Return ONLY this JSON (do not change the structure, only fill "goal" and "reasoning_summary"):\n\n'
        '{{"phase": "EVIDENCE_GATHERING", "goal": "Search for {query}", "reasoning_summary": "Searching web for relevant information.", '
        '"tool_request": {{"tool_name": "web_search", "arguments": {{"query": "{query}"}}}}, '
        '"confidence": 0.3, "done": false, "transition_to": null, "hypotheses": []}}'
    ),
    "EVIDENCE_GATHERING_FETCH": (
        'Return ONLY this JSON (do not change the structure):\n\n'
        '{{"phase": "EVIDENCE_GATHERING", "goal": "Fetch page content", "reasoning_summary": "Reading page for detailed information.", '
        '"tool_request": {{"tool_name": "web_fetch", "arguments": {{"url": "{url}"}}}}, '
        '"confidence": 0.4, "done": false, "transition_to": null, "hypotheses": []}}'
    ),
    "EVIDENCE_GATHERING_DONE": (
        'Return ONLY this JSON:\n\n'
        '{{"phase": "EVIDENCE_GATHERING", "goal": "Enough evidence gathered", "reasoning_summary": "Collected sufficient evidence to analyze.", '
        '"tool_request": null, "confidence": 0.5, "done": true, "transition_to": "ANALYSIS", "hypotheses": []}}'
    ),
    "ANALYSIS": (
        'You are a research agent analyzing evidence.\n\n'
        'Query: {query}\n\n'
        'Fill in and return ONLY the JSON:\n'
        '{{"phase": "ANALYSIS", "goal": "FILL: analyze evidence", "reasoning_summary": "FILL: analysis", '
        '"tool_request": null, "confidence": 0.6, "done": true, "transition_to": "SYNTHESIZE", "hypotheses": []}}'
    ),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class EvidenceGathererMixin:
    """Methods for parallel evidence gathering — search, fetch, save."""

    async def _auto_save_search_evidence(
        self,
        search_results: list[dict],
        session: Session,
        repo: EvidenceRepository,
        step_num: int,
    ) -> None:
        """Save snippets from search results as evidence and fetch top URLs."""
        from src.evidence_store.schemas import EvidenceCreate

        saved = 0
        seen_urls = set(session.fetched_urls)  # Skip already-fetched URLs
        for sr in search_results[:5]:
            url = sr.get("url", "")
            snippet = sr.get("snippet", sr.get("title", ""))
            if not snippet:
                continue
            # Skip duplicates: same URL already saved as evidence
            if url and url in seen_urls:
                continue
            if url:
                seen_urls.add(url)
            try:
                item = EvidenceCreate(
                    claim=snippet[:300],
                    source_url=url,
                    source_title=sr.get("title", ""),
                    source_type="web",
                    confidence=0.5,
                )
                await repo.add_evidence(
                    run_id=session.run_id, step_number=step_num, item=item,
                )
                saved += 1
            except Exception as exc:
                _print(f"    Auto-save evidence error: {exc}")
        if saved:
            _print(f"    Auto-saved {saved} evidence items from snippets")

        # Parallel fetch top URLs (skip video platforms — no useful text)
        fetch_urls = [
            sr["url"] for sr in search_results[:3]
            if sr.get("url") and sr["url"] not in session.fetched_urls
            and not _should_skip_url(sr["url"])
        ]
        if fetch_urls:
            _print(f"    PARALLEL FETCH: {len(fetch_urls)} URLs...")
            fetch_results = await self._parallel_fetch(
                fetch_urls, session, repo, step_num,
            )
            _print(f"    PARALLEL FETCH done: {fetch_results} pages saved as evidence")
            saved += fetch_results

        # Track evidence and advance research plan
        if saved > 0:
            session.increment_current_evidence(saved)
            session.mark_current_query_searched()
            stage = session.current_stage
            if stage and stage.all_searched:
                next_stage = session.advance_stage()
                if next_stage:
                    _print(
                        f"  >>> STAGE COMPLETE: '{stage.name}' "
                        f"(evidence: {stage.total_evidence})"
                    )
                    _print(
                        f"  >>> NEXT STAGE: '{next_stage.name}' "
                        f"({session.current_stage_idx+1}/{len(session.research_stages)})"
                    )
                elif session.all_stages_done:
                    _print("  >>> ALL RESEARCH STAGES COMPLETE — ready for ANALYSIS")

    # ------------------------------------------------------------------
    # Critic
    # ------------------------------------------------------------------

    async def _parallel_search_batch(
        self,
        queries: list[str],
        session: Session,
        repo: EvidenceRepository,
        step_number: int,
    ) -> int:
        """Execute multiple web searches + fetches in parallel. Returns total evidence saved."""
        from src.tools.web_search import web_search
        from src.evidence_store.schemas import EvidenceCreate

        _print(f"    PARALLEL SEARCH: {len(queries)} queries simultaneously")
        for i, q in enumerate(queries):
            _print(f"      [{i+1}] {q}")

        async def _do_search(query: str) -> tuple[str, ToolResult]:
            try:
                result = await web_search({"query": query})
                return query, result
            except Exception as e:
                return query, ToolResult(success=False, error=str(e))

        search_tasks = [_do_search(q) for q in queries]
        search_results = await asyncio.gather(*search_tasks, return_exceptions=True)

        all_fetch_urls: list[str] = []
        total_saved = 0
        filtered_count = 0

        # Build relevance scorer from search queries + original query.
        # Use low threshold (0.03) because decomposed sub-queries naturally
        # have low TF-IDF overlap with the full user query (e.g. "classical
        # mechanics Maxwell equations" vs "explain Einstein's relativity").
        # Tested: 0.05 still filters "maxwell equations" snippets (score=0.043).
        combined_query = session.query + " " + " ".join(queries)
        scorer = RelevanceScorer(combined_query, threshold=0.03)

        # First pass: collect all snippets to build IDF corpus
        all_snippets: list[tuple[str, dict, str]] = []  # (query, sr_dict, snippet)
        parsed_results: list[tuple[str, list[dict]]] = []

        for result in search_results:
            if isinstance(result, Exception):
                continue
            query, tool_result = result
            session.add_searched_query(query)

            if not tool_result.success or not tool_result.data:
                err = (tool_result.error or "(no error message)")[:200]
                _print(f"      SEARCH FAILED: {query[:60]} — {err}")
                continue

            results_list = tool_result.data.get("results", [])
            _print(f"      SEARCH OK: '{query[:50]}' → {len(results_list)} results")
            parsed_results.append((query, results_list))

            for sr in results_list[:5]:
                snippet = sr.get("snippet", sr.get("title", ""))
                if snippet:
                    scorer.add_document(snippet)
                    all_snippets.append((query, sr, snippet))

        # Build IDF from all collected snippets
        scorer.build()

        # Second pass: filter and save using semantic relevance
        saved_urls: set[str] = set(session.fetched_urls)  # Dedup against already-fetched

        for query, results_list in parsed_results:
            for sr in results_list[:3]:
                url = sr.get("url", "")
                title = sr.get("title", "")[:50]
                if url:
                    _print(f"        -> {title}: {url}")

            for sr in results_list[:5]:
                snippet = sr.get("snippet", sr.get("title", ""))
                if not snippet:
                    continue
                url = sr.get("url", "")

                # URL deduplication: skip if we already saved a snippet from this URL
                if url and url in saved_urls:
                    filtered_count += 1
                    continue
                if url:
                    saved_urls.add(url)

                # Semantic relevance check
                rel_score = scorer.score_with_url(snippet, url)
                if rel_score < scorer.threshold:
                    filtered_count += 1
                    continue

                try:
                    item = EvidenceCreate(
                        claim=snippet[:300],
                        source_url=url,
                        source_title=sr.get("title", ""),
                        source_type="web",
                        confidence=min(0.5 + rel_score * 0.3, 0.8),  # Higher relevance → higher confidence
                    )
                    await repo.add_evidence(
                        run_id=session.run_id, step_number=step_number, item=item,
                    )
                    total_saved += 1
                except Exception:
                    pass

            for sr in results_list[:3]:
                url = sr.get("url", "")
                snippet = sr.get("snippet", "")
                if (url
                        and url not in session.fetched_urls
                        and url not in all_fetch_urls
                        and not _should_skip_url(url)
                        and scorer.score_with_url(snippet or url, url) >= scorer.threshold):
                    all_fetch_urls.append(url)

        if filtered_count:
            _print(f"    RELEVANCE FILTER: {filtered_count} irrelevant results skipped")

        if all_fetch_urls:
            fetch_batch = all_fetch_urls[:settings.parallel_fetches]
            _print(f"    PARALLEL FETCH: {len(fetch_batch)} URLs from all searches...")
            fetch_saved = await self._parallel_fetch(fetch_batch, session, repo, step_number)
            total_saved += fetch_saved
            _print(f"    PARALLEL FETCH done: {fetch_saved} evidence items from pages")

        _print(f"    BATCH COMPLETE: {total_saved} total evidence items saved")
        return total_saved

    async def _parallel_fetch(
        self,
        urls: list[str],
        session: Session,
        repo: EvidenceRepository,
        step_number: int,
    ) -> int:
        """Fetch multiple URLs in parallel and save as evidence.

        Auto-detects PDF URLs and routes them through pdf_read instead of web_fetch.
        """
        from src.tools.web_fetch import web_fetch
        from src.tools.pdf_read import pdf_read
        from src.evidence_store.schemas import EvidenceCreate

        async def _fetch_one(url: str) -> tuple[str, ToolResult]:
            try:
                # Skip video platforms — no useful text
                if _should_skip_url(url):
                    return url, ToolResult(success=False, error="Skipped: video platform URL")
                # Auto-detect PDF → use pdf_read tool
                url_clean = url.lower().split("?")[0]
                if url_clean.endswith(".pdf"):
                    _print(f"      -> PDF detected, using pdf_read: {url[:80]}")
                    result = await pdf_read({"url": url})
                else:
                    result = await web_fetch({"url": url})
                return url, result
            except Exception as e:
                return url, ToolResult(success=False, error=str(e))

        tasks = [_fetch_one(url) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        saved = 0
        for result in results:
            if isinstance(result, Exception):
                continue
            url, fetch_result = result
            session.add_fetched_url(url)

            if not fetch_result.success or not fetch_result.data:
                _print(f"      -> FETCH FAILED: {url[:80]}")
                continue

            text = fetch_result.data.get("text", "")
            title = fetch_result.data.get("title", "")
            if not text or len(text) < 50:
                continue

            _print(f"      -> Fetched ({len(text)} chars): {url[:80]}")

            chunks = self._chunk_text(text, max_chunk=500)
            for chunk in chunks[:3]:
                try:
                    item = EvidenceCreate(
                        claim=chunk,
                        source_url=url,
                        source_title=title,
                        source_type="web",
                        confidence=0.7,
                    )
                    await repo.add_evidence(
                        run_id=session.run_id, step_number=step_number, item=item,
                    )
                    saved += 1
                except Exception:
                    pass

        return saved

    @staticmethod
    def _chunk_text(text: str, max_chunk: int = 500) -> list[str]:
        """Split text into chunks at paragraph boundaries."""
        paragraphs = text.split("\n\n")
        chunks: list[str] = []
        current = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(current) + len(para) + 2 > max_chunk and current:
                chunks.append(current.strip())
                current = para
            else:
                current = current + "\n\n" + para if current else para
        if current.strip():
            chunks.append(current.strip())
        return chunks
