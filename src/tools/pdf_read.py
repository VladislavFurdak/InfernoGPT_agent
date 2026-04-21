"""PDF reading tool: download and extract text from PDF files."""

from __future__ import annotations

import tempfile
from typing import Any

import httpx

from config.settings import settings
from src.logging_.logger import get_logger
from src.tools.registry import ToolResult

logger = get_logger(__name__)

MAX_PDF_TEXT_LENGTH = 15000
MAX_PDF_PAGES = 50
MAX_PDF_SIZE_MB = 20


async def pdf_read(arguments: dict[str, Any], **kwargs) -> ToolResult:
    """Download a PDF from URL and extract text deterministically using PyMuPDF.

    No LLM involved — pure text extraction with layout preservation.
    """
    url = arguments.get("url", "")
    if not url:
        return ToolResult(success=False, error="Empty URL")

    # Optional: limit pages to extract
    max_pages = arguments.get("max_pages", MAX_PDF_PAGES)

    logger.info("pdf_read_start", url=url[:120])

    # 1. Download the PDF
    try:
        async with httpx.AsyncClient(
            timeout=settings.zyte_timeout_seconds,
            follow_redirects=True,
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            pdf_bytes = resp.content
    except httpx.HTTPStatusError as e:
        return ToolResult(
            success=False,
            error=f"PDF download failed: HTTP {e.response.status_code}",
        )
    except Exception as e:
        return ToolResult(success=False, error=f"PDF download failed: {e}")

    # 2. Check size
    size_mb = len(pdf_bytes) / (1024 * 1024)
    if size_mb > MAX_PDF_SIZE_MB:
        return ToolResult(
            success=False,
            error=f"PDF too large: {size_mb:.1f} MB (max {MAX_PDF_SIZE_MB} MB)",
        )

    # 3. Extract text with PyMuPDF
    try:
        import fitz  # pymupdf

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name

        doc = fitz.open(tmp_path)
        total_pages = len(doc)
        pages_to_read = min(total_pages, max_pages)

        text_parts = []
        for page_num in range(pages_to_read):
            page = doc[page_num]
            page_text = page.get_text("text")
            if page_text.strip():
                text_parts.append(f"--- Page {page_num + 1} ---\n{page_text.strip()}")

        doc.close()
        full_text = "\n\n".join(text_parts)

    except Exception as e:
        return ToolResult(success=False, error=f"PDF parsing failed: {e}")

    if not full_text.strip():
        return ToolResult(
            success=True,
            data={
                "url": url,
                "text": "",
                "total_pages": total_pages,
                "pages_read": pages_to_read,
                "full_length": 0,
            },
        )

    # 4. Truncate if needed
    full_length = len(full_text)
    text = full_text[:MAX_PDF_TEXT_LENGTH]
    if full_length > MAX_PDF_TEXT_LENGTH:
        text += "\n... [truncated]"

    logger.info(
        "pdf_read_done",
        url=url[:80],
        pages=total_pages,
        pages_read=pages_to_read,
        text_len=full_length,
    )

    return ToolResult(
        success=True,
        data={
            "url": url,
            "text": text,
            "total_pages": total_pages,
            "pages_read": pages_to_read,
            "full_length": full_length,
        },
    )
