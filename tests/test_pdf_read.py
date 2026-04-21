"""Unit tests for src/tools/pdf_read.py — PDF text extraction."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.tools.pdf_read import MAX_PDF_SIZE_MB, MAX_PDF_TEXT_LENGTH, pdf_read


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_pdf_bytes() -> bytes:
    """Create a minimal valid PDF with text using PyMuPDF."""
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "This is test content from a PDF document.")
    page.insert_text((72, 100), "Second line of text with important data.")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_multipage_pdf(num_pages: int) -> bytes:
    """Create a multi-page PDF."""
    import fitz

    doc = fitz.open()
    for i in range(num_pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Content on page {i + 1}.")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _mock_httpx_get(content: bytes, status_code: int = 200):
    """Create a mock for httpx.AsyncClient.get."""
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.content = content
    mock_resp.raise_for_status = MagicMock()
    if status_code >= 400:
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "error", request=MagicMock(), response=mock_resp,
        )
    return mock_resp


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPdfRead:
    @pytest.mark.asyncio
    async def test_empty_url_returns_error(self):
        result = await pdf_read({"url": ""})
        assert not result.success
        assert "Empty URL" in result.error

    @pytest.mark.asyncio
    async def test_missing_url_returns_error(self):
        result = await pdf_read({})
        assert not result.success

    @pytest.mark.asyncio
    async def test_successful_pdf_extraction(self):
        pdf_bytes = _make_pdf_bytes()
        mock_resp = _mock_httpx_get(pdf_bytes)

        with patch("src.tools.pdf_read.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await pdf_read({"url": "https://example.com/paper.pdf"})

        assert result.success
        assert "test content" in result.data["text"]
        assert result.data["total_pages"] == 1
        assert result.data["pages_read"] == 1
        assert result.data["url"] == "https://example.com/paper.pdf"

    @pytest.mark.asyncio
    async def test_multipage_pdf(self):
        pdf_bytes = _make_multipage_pdf(5)
        mock_resp = _mock_httpx_get(pdf_bytes)

        with patch("src.tools.pdf_read.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await pdf_read({"url": "https://example.com/doc.pdf"})

        assert result.success
        assert result.data["total_pages"] == 5
        assert result.data["pages_read"] == 5
        assert "Page 1" in result.data["text"]
        assert "Page 5" in result.data["text"]

    @pytest.mark.asyncio
    async def test_max_pages_limit(self):
        pdf_bytes = _make_multipage_pdf(10)
        mock_resp = _mock_httpx_get(pdf_bytes)

        with patch("src.tools.pdf_read.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await pdf_read({"url": "https://example.com/doc.pdf", "max_pages": 3})

        assert result.success
        assert result.data["total_pages"] == 10
        assert result.data["pages_read"] == 3
        assert "Page 3" in result.data["text"]
        assert "Page 4" not in result.data["text"]

    @pytest.mark.asyncio
    async def test_http_error_returns_failure(self):
        mock_resp = _mock_httpx_get(b"", status_code=404)

        with patch("src.tools.pdf_read.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await pdf_read({"url": "https://example.com/missing.pdf"})

        assert not result.success
        assert "404" in result.error

    @pytest.mark.asyncio
    async def test_oversized_pdf_rejected(self):
        # Simulate a PDF larger than MAX_PDF_SIZE_MB
        huge_bytes = b"x" * (MAX_PDF_SIZE_MB * 1024 * 1024 + 1)
        mock_resp = _mock_httpx_get(huge_bytes)

        with patch("src.tools.pdf_read.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await pdf_read({"url": "https://example.com/huge.pdf"})

        assert not result.success
        assert "too large" in result.error

    @pytest.mark.asyncio
    async def test_network_error_returns_failure(self):
        with patch("src.tools.pdf_read.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.side_effect = httpx.ConnectError("Connection refused")
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await pdf_read({"url": "https://unreachable.com/doc.pdf"})

        assert not result.success
        assert "download failed" in result.error.lower()

    @pytest.mark.asyncio
    async def test_result_data_keys(self):
        pdf_bytes = _make_pdf_bytes()
        mock_resp = _mock_httpx_get(pdf_bytes)

        with patch("src.tools.pdf_read.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await pdf_read({"url": "https://example.com/paper.pdf"})

        assert result.success
        required_keys = {"url", "text", "total_pages", "pages_read", "full_length"}
        assert required_keys == set(result.data.keys())
