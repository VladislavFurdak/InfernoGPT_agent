"""Web fetch tool: extract clean page content via Zyte API."""

from __future__ import annotations

from typing import Any

import httpx

from config.settings import settings
from src.logging_.logger import get_logger
from src.tools.registry import ToolResult

logger = get_logger(__name__)

MAX_TEXT_LENGTH = 12000


async def web_fetch(arguments: dict[str, Any], **kwargs) -> ToolResult:
    """Fetch a webpage and return cleaned text, title, and metadata via Zyte API.

    Zyte handles proxies, JS rendering, and content extraction server-side.
    Returns ``pageContent`` (clean text) plus metadata (title, headline).
    """
    url = arguments.get("url", "")
    if not url:
        return ToolResult(success=False, error="Empty URL")

    payload: dict[str, Any] = {
        "url": url,
        "pageContent": True,
        "pageContentOptions": {"extractFrom": "httpResponseBody"},
        "device": "desktop",
        "followRedirect": True,
    }

    logger.info("zyte_fetch", url=url[:120])

    try:
        async with httpx.AsyncClient(timeout=settings.zyte_timeout_seconds) as client:
            resp = await client.post(
                settings.zyte_base_url,
                auth=(settings.zyte_api_key, ""),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        return ToolResult(
            success=False,
            error=f"Zyte API error: {e.response.status_code} {e.response.text[:200]}",
        )
    except Exception as e:
        return ToolResult(success=False, error=f"Fetch failed: {e}")

    # --- Extract content and metadata ---
    # pageContent can be a dict {"headline", "title", "itemMain"} or a string
    raw_content = data.get("pageContent", "")
    if isinstance(raw_content, dict):
        page_content = raw_content.get("itemMain", "") or ""
        title = raw_content.get("title", "") or ""
        headline = raw_content.get("headline", "") or ""
    else:
        page_content = raw_content or ""
        title = data.get("title", "") or ""
        headline = data.get("headline", "") or ""
    canonical_url = data.get("canonicalUrl", "") or data.get("url", url)

    # Use headline as title fallback
    if not title and headline:
        title = headline

    # Truncate text
    text = page_content[:MAX_TEXT_LENGTH]
    if len(page_content) > MAX_TEXT_LENGTH:
        text += "\n... [truncated]"

    metadata = data.get("metadata", {})
    date_downloaded = metadata.get("dateDownloaded") if metadata else None

    logger.info(
        "zyte_result",
        url=url[:80],
        title=title[:60],
        content_len=len(page_content),
    )

    return ToolResult(
        success=True,
        data={
            "url": canonical_url,
            "title": title,
            "date": date_downloaded,
            "author": None,
            "text": text,
            "full_length": len(page_content),
        },
    )
