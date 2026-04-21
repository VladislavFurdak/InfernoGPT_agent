"""Web search tool via Serper.dev (Google Search API)."""

from __future__ import annotations

from typing import Any

import httpx

from config.settings import settings
from src.logging_.logger import get_logger
from src.tools.locale_detector import detect_locale
from src.tools.registry import ToolResult

logger = get_logger(__name__)


async def web_search(arguments: dict[str, Any], **kwargs) -> ToolResult:
    """Search the web via Serper.dev Google Search API.

    Detects country (gl) and language (hl) from query context automatically.
    Serper returns ``organic`` results with ``title``, ``link``, ``snippet``.
    """
    query = arguments.get("query", "")
    top_k = arguments.get("top_k", settings.search_top_k)

    if not query:
        return ToolResult(success=False, error="Empty search query")

    # Sanitize query: fix common 7B model output issues
    # 1. Leading "'s " / "s " from broken possessives (e.g. "s theory" → bad query)
    import re as _re
    query = query.strip()
    if _re.match(r"^[''\u2019]?s\s", query):
        # Query starts with orphaned possessive — likely "Einstein's" was truncated
        query = _re.sub(r"^[''\u2019]?s\s+", "", query)
    # 2. Normalize smart quotes to ASCII
    query = query.replace("\u2018", "'").replace("\u2019", "'")
    query = query.replace("\u201c", '"').replace("\u201d", '"')

    # --- Locale detection ---
    gl = settings.search_default_gl
    hl = settings.search_default_hl
    if not gl or not hl:
        detected_gl, detected_hl = detect_locale(query)
        gl = gl or detected_gl
        hl = hl or detected_hl

    # --- Build Serper payload ---
    payload: dict[str, Any] = {"q": query}
    if gl:
        payload["gl"] = gl
    if hl and hl != "en":
        # Serper defaults to English; only set hl for non-English
        payload["hl"] = hl

    headers = {
        "X-API-KEY": settings.serper_api_key,
        "Content-Type": "application/json",
    }

    locale_info = f"gl={gl or 'auto'} hl={hl or 'en'}"
    logger.info("serper_search", query=query[:80], locale=locale_info)

    try:
        async with httpx.AsyncClient(timeout=settings.step_timeout_web_fetch) as client:
            resp = await client.post(
                settings.serper_base_url,
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        return ToolResult(
            success=False,
            error=f"Serper API error: {e.response.status_code} {e.response.text[:200]}",
        )
    except Exception as e:
        return ToolResult(success=False, error=f"Search failed: {e}")

    # --- Parse organic results ---
    organic = data.get("organic", [])

    results = []
    for item in organic[:top_k]:
        results.append({
            "title": item.get("title", ""),
            "url": item.get("link", ""),
            "snippet": (item.get("snippet", "") or "")[:300],
            "position": item.get("position"),
            "date": item.get("date"),
        })

    credits_used = data.get("credits", 0)
    logger.info(
        "serper_results",
        query=query[:60],
        count=len(results),
        credits=credits_used,
    )

    return ToolResult(
        success=True,
        data={
            "query": query,
            "result_count": len(results),
            "results": results,
            "locale": {"gl": gl, "hl": hl},
        },
    )
