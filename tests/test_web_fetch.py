"""Unit tests for src/tools/web_fetch.py — Zyte API content extraction."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.tools.web_fetch import MAX_TEXT_LENGTH, web_fetch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _zyte_response(
    page_content: str = "Extracted page text here.",
    title: str = "Page Title",
    headline: str = "Page Headline",
    url: str = "https://example.com",
    canonical_url: str = "https://example.com",
    date_downloaded: str = "2026-03-21T12:00:00Z",
) -> dict:
    """Build a realistic Zyte API response (pageContent as dict)."""
    return {
        "pageContent": {
            "itemMain": page_content,
            "title": title,
            "headline": headline,
        },
        "url": url,
        "canonicalUrl": canonical_url,
        "statusCode": 200,
        "metadata": {
            "probability": 0.99,
            "dateDownloaded": date_downloaded,
        },
    }


def _mock_httpx_post(response_data: dict, status_code: int = 200):
    """Create a mock for httpx.AsyncClient.post that returns given data."""
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.json.return_value = response_data
    mock_resp.raise_for_status = MagicMock()
    if status_code >= 400:
        mock_resp.text = "error"
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "error", request=MagicMock(), response=mock_resp,
        )
    return mock_resp


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestWebFetch:
    @pytest.mark.asyncio
    async def test_empty_url_returns_error(self):
        result = await web_fetch({"url": ""})
        assert not result.success
        assert "Empty URL" in result.error

    @pytest.mark.asyncio
    async def test_missing_url_returns_error(self):
        result = await web_fetch({})
        assert not result.success

    @pytest.mark.asyncio
    async def test_successful_fetch(self):
        data = _zyte_response()
        mock_resp = _mock_httpx_post(data)

        with patch("src.tools.web_fetch.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await web_fetch({"url": "https://example.com"})

        assert result.success
        assert result.data["title"] == "Page Title"
        assert result.data["text"] == "Extracted page text here."
        assert result.data["url"] == "https://example.com"
        assert result.data["date"] == "2026-03-21T12:00:00Z"
        assert result.data["full_length"] == len("Extracted page text here.")

    @pytest.mark.asyncio
    async def test_headline_used_as_title_fallback(self):
        data = _zyte_response(title="", headline="Headline Fallback")
        mock_resp = _mock_httpx_post(data)

        with patch("src.tools.web_fetch.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await web_fetch({"url": "https://example.com"})

        assert result.success
        assert result.data["title"] == "Headline Fallback"

    @pytest.mark.asyncio
    async def test_text_truncation(self):
        long_text = "A" * (MAX_TEXT_LENGTH + 500)
        data = _zyte_response(page_content=long_text)
        mock_resp = _mock_httpx_post(data)

        with patch("src.tools.web_fetch.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await web_fetch({"url": "https://example.com"})

        assert result.success
        assert result.data["text"].endswith("... [truncated]")
        assert result.data["full_length"] == MAX_TEXT_LENGTH + 500

    @pytest.mark.asyncio
    async def test_http_error_returns_failure(self):
        mock_resp = _mock_httpx_post({}, status_code=403)

        with patch("src.tools.web_fetch.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await web_fetch({"url": "https://blocked.com"})

        assert not result.success
        assert "Zyte API error" in result.error

    @pytest.mark.asyncio
    async def test_network_error_returns_failure(self):
        with patch("src.tools.web_fetch.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.side_effect = httpx.ConnectError("Connection refused")
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await web_fetch({"url": "https://unreachable.com"})

        assert not result.success
        assert "Fetch failed" in result.error

    @pytest.mark.asyncio
    async def test_empty_page_content(self):
        data = _zyte_response(page_content="")
        mock_resp = _mock_httpx_post(data)

        with patch("src.tools.web_fetch.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await web_fetch({"url": "https://example.com"})

        assert result.success
        assert result.data["text"] == ""
        assert result.data["full_length"] == 0

    @pytest.mark.asyncio
    async def test_canonical_url_used(self):
        data = _zyte_response(
            url="https://example.com/page?ref=123",
            canonical_url="https://example.com/page",
        )
        mock_resp = _mock_httpx_post(data)

        with patch("src.tools.web_fetch.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await web_fetch({"url": "https://example.com/page?ref=123"})

        assert result.success
        assert result.data["url"] == "https://example.com/page"

    @pytest.mark.asyncio
    async def test_missing_metadata_handled(self):
        data = {
            "pageContent": "Some content",
            "url": "https://example.com",
        }
        mock_resp = _mock_httpx_post(data)

        with patch("src.tools.web_fetch.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await web_fetch({"url": "https://example.com"})

        assert result.success
        assert result.data["title"] == ""
        assert result.data["date"] is None

    @pytest.mark.asyncio
    async def test_result_data_keys_match_runner_expectations(self):
        """Verify output keys match what runner.py expects: url, title, text, date, author."""
        data = _zyte_response()
        mock_resp = _mock_httpx_post(data)

        with patch("src.tools.web_fetch.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await web_fetch({"url": "https://example.com"})

        assert result.success
        required_keys = {"url", "title", "text", "date", "author", "full_length"}
        assert required_keys == set(result.data.keys())
