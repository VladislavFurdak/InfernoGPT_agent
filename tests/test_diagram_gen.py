"""Unit tests for src/tools/diagram_gen.py — GPT + Kroki diagram generation."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.tools.diagram_gen import diagram_gen


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_gpt_response(mermaid_code: str, diagram_type: str = "flowchart") -> MagicMock:
    """Create a mock for ChatGPT API response."""
    gpt_data = {
        "choices": [{
            "message": {
                "content": json.dumps({
                    "diagram_type": diagram_type,
                    "title": "Test Diagram",
                    "mermaid_code": mermaid_code,
                    "assumptions": [],
                    "warnings": [],
                }),
            },
        }],
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = gpt_data
    mock_resp.raise_for_status = MagicMock()
    return mock_resp


def _mock_kroki_response(content: bytes = b"<svg></svg>") -> MagicMock:
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = content
    mock_resp.raise_for_status = MagicMock()
    return mock_resp


def _mock_http_error(status_code: int, text: str = "error") -> MagicMock:
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.text = text
    mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
        "error", request=MagicMock(), response=mock_resp,
    )
    return mock_resp


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDiagramGen:
    @pytest.mark.asyncio
    async def test_missing_goal_returns_error(self):
        result = await diagram_gen({"elements": ["A", "B"]})
        assert not result.success
        assert "goal" in result.error.lower()

    @pytest.mark.asyncio
    async def test_empty_goal_returns_error(self):
        result = await diagram_gen({"goal": ""})
        assert not result.success

    @pytest.mark.asyncio
    async def test_unsupported_format_returns_error(self):
        result = await diagram_gen({"goal": "test", "output_format": "pdf"})
        assert not result.success
        assert "Unsupported format" in result.error

    @pytest.mark.asyncio
    async def test_successful_generation(self, tmp_path):
        gpt_resp = _mock_gpt_response("flowchart LR\n  A --> B")
        kroki_resp = _mock_kroki_response(b"<svg><rect/></svg>")

        with (
            patch("src.tools.diagram_gen.httpx.AsyncClient") as mock_client_cls,
            patch("src.tools.diagram_gen.settings") as mock_settings,
        ):
            mock_settings.openai_api_key = "test-key"
            mock_settings.openai_model = "gpt-4.1-nano"
            mock_settings.openai_base_url = "https://api.openai.com/v1"
            mock_settings.kroki_base_url = "http://localhost:8000"
            mock_settings.artifacts_path = tmp_path

            mock_client = AsyncMock()
            # First call = GPT, second call = Kroki
            mock_client.post.side_effect = [gpt_resp, kroki_resp]
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await diagram_gen({
                "goal": "Show process flow A to B",
                "elements": ["A", "B"],
                "relationships": ["A connects to B"],
            })

        assert result.success
        assert result.data["diagram_type"] == "flowchart"
        assert result.data["mermaid_code"] == "flowchart LR\n  A --> B"
        assert "file_path" in result.data
        assert "source_path" in result.data

    @pytest.mark.asyncio
    async def test_gpt_api_error(self):
        gpt_err = _mock_http_error(429, "rate limited")

        with (
            patch("src.tools.diagram_gen.httpx.AsyncClient") as mock_client_cls,
            patch("src.tools.diagram_gen.settings") as mock_settings,
        ):
            mock_settings.openai_api_key = "test-key"
            mock_settings.openai_model = "gpt-4.1-nano"
            mock_settings.openai_base_url = "https://api.openai.com/v1"

            mock_client = AsyncMock()
            mock_client.post.return_value = gpt_err
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await diagram_gen({"goal": "test diagram"})

        assert not result.success
        assert "ChatGPT API error" in result.error

    @pytest.mark.asyncio
    async def test_kroki_connection_error(self):
        gpt_resp = _mock_gpt_response("flowchart LR\n  A --> B")

        with (
            patch("src.tools.diagram_gen.httpx.AsyncClient") as mock_client_cls,
            patch("src.tools.diagram_gen.settings") as mock_settings,
        ):
            mock_settings.openai_api_key = "test-key"
            mock_settings.openai_model = "gpt-4.1-nano"
            mock_settings.openai_base_url = "https://api.openai.com/v1"
            mock_settings.kroki_base_url = "http://localhost:8000"

            mock_client = AsyncMock()
            mock_client.post.side_effect = [gpt_resp, httpx.ConnectError("refused")]
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await diagram_gen({"goal": "test diagram"})

        assert not result.success
        assert "Cannot connect to Kroki" in result.error

    @pytest.mark.asyncio
    async def test_result_data_keys(self, tmp_path):
        gpt_resp = _mock_gpt_response("sequenceDiagram\n  A->>B: hello", "sequenceDiagram")
        kroki_resp = _mock_kroki_response(b"<svg></svg>")

        with (
            patch("src.tools.diagram_gen.httpx.AsyncClient") as mock_client_cls,
            patch("src.tools.diagram_gen.settings") as mock_settings,
        ):
            mock_settings.openai_api_key = "test-key"
            mock_settings.openai_model = "gpt-4.1-nano"
            mock_settings.openai_base_url = "https://api.openai.com/v1"
            mock_settings.kroki_base_url = "http://localhost:8000"
            mock_settings.artifacts_path = tmp_path

            mock_client = AsyncMock()
            mock_client.post.side_effect = [gpt_resp, kroki_resp]
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await diagram_gen({"goal": "Show message flow"})

        assert result.success
        required_keys = {
            "file_path", "source_path", "diagram_type", "title",
            "mermaid_code", "output_format", "size_bytes",
            "assumptions", "warnings",
        }
        assert required_keys == set(result.data.keys())
