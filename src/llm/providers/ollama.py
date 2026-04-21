"""Ollama native API adapter.

Uses ``POST /api/generate`` with a ``format`` field for structured output —
this is Ollama's unique affordance over plain chat APIs and the reason we
keep a dedicated adapter rather than talking to Ollama over its
OpenAI-compatible shim.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from src.llm.provider import (
    LLMAuthError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    Usage,
)
from src.logging_.logger import get_logger

logger = get_logger(__name__)


class OllamaProvider:
    """Adapter for Ollama's native API (not the OpenAI-compatible shim).

    Relies on ``format: <json_schema>`` for structured output. Exposes streaming
    via ``/api/generate`` with ``stream=true``. A semaphore serializes calls
    so a single GPU is not overloaded by concurrent sessions.
    """

    name = "ollama"
    supports_streaming = True

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_token: str = "",
        verify_ssl: bool = True,
        timeout_s: float = 300.0,
        parallel_calls: int = 1,
    ) -> None:
        # Strip /v1 if user supplied an OpenAI-style URL by mistake.
        self._base_url = base_url.replace("/v1", "").rstrip("/")
        self.default_model = model
        self._timeout_s = timeout_s
        self._headers: dict[str, str] = {}
        if api_token:
            self._headers["Authorization"] = f"Bearer {api_token}"
        self._verify_ssl = verify_ssl
        self._client: httpx.AsyncClient | None = None
        self._parallel_calls = max(1, parallel_calls)
        self._sem: asyncio.Semaphore | None = None

    # -- internals --------------------------------------------------------

    def _get_sem(self) -> asyncio.Semaphore:
        if self._sem is None:
            self._sem = asyncio.Semaphore(self._parallel_calls)
        return self._sem

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout_s, connect=10.0),
                headers=self._headers,
                verify=self._verify_ssl,
            )
        return self._client

    @staticmethod
    def _options(
        temperature: float | None,
        max_tokens: int | None,
        num_ctx: int | None,
        extra_options: dict[str, Any] | None,
    ) -> dict[str, Any]:
        opts: dict[str, Any] = {
            "top_p": 0.9,
            "top_k": 40,
            "repeat_penalty": 1.15,
        }
        if temperature is not None:
            opts["temperature"] = temperature
        if max_tokens is not None:
            opts["num_predict"] = max_tokens
        if num_ctx is not None:
            opts["num_ctx"] = num_ctx
        if extra_options:
            opts.update(extra_options)
        return opts

    def _build_payload(
        self,
        *,
        prompt: str,
        system: str | None,
        json_schema: dict | None,
        model: str | None,
        temperature: float | None,
        max_tokens: int | None,
        num_ctx: int | None,
        stream: bool,
        extra_options: dict[str, Any] | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or self.default_model,
            "prompt": prompt,
            "stream": stream,
            "options": self._options(temperature, max_tokens, num_ctx, extra_options),
        }
        if system is not None:
            payload["system"] = system
        if json_schema is not None:
            payload["format"] = json_schema
        return payload

    @staticmethod
    def _map_http_error(exc: httpx.HTTPStatusError) -> LLMProviderError:
        status = exc.response.status_code
        if status in (401, 403):
            return LLMAuthError(f"Ollama auth error: {status}")
        if status == 429:
            return LLMRateLimitError("Ollama rate-limited (429)")
        return LLMProviderError(f"Ollama HTTP {status}: {exc.response.text[:200]}")

    # -- public API -------------------------------------------------------

    async def generate(
        self,
        *,
        prompt: str,
        system: str | None = None,
        json_schema: dict | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        num_ctx: int | None = None,
        timeout_s: float | None = None,
        extra_options: dict[str, Any] | None = None,
    ) -> LLMResponse:
        client = await self._get_client()
        payload = self._build_payload(
            prompt=prompt, system=system, json_schema=json_schema,
            model=model, temperature=temperature, max_tokens=max_tokens,
            num_ctx=num_ctx, stream=False, extra_options=extra_options,
        )
        started = time.monotonic()
        async with self._get_sem():
            try:
                timeout = httpx.Timeout(timeout_s or self._timeout_s, connect=10.0)
                resp = await client.post(
                    f"{self._base_url}/api/generate", json=payload, timeout=timeout,
                )
                resp.raise_for_status()
            except httpx.TimeoutException as exc:
                elapsed = time.monotonic() - started
                logger.error("llm_call_timeout", provider=self.name,
                             model=payload["model"], elapsed_s=round(elapsed, 2))
                raise LLMTimeoutError("Ollama request timed out") from exc
            except httpx.HTTPStatusError as exc:
                raise self._map_http_error(exc) from exc
            except httpx.HTTPError as exc:
                raise LLMProviderError(f"Ollama transport error: {exc}") from exc

        data = resp.json()
        elapsed = time.monotonic() - started
        finish_reason = data.get("done_reason", "stop")
        usage = Usage(
            input_tokens=int(data.get("prompt_eval_count") or 0),
            output_tokens=int(data.get("eval_count") or 0),
        )
        logger.info(
            "llm_call",
            provider=self.name,
            model=payload["model"],
            elapsed_s=round(elapsed, 2),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            finish_reason=finish_reason,
        )
        if finish_reason == "length":
            logger.warning("llm_truncated", provider=self.name,
                           model=payload["model"], output_tokens=usage.output_tokens)
        return LLMResponse(
            text=data.get("response", ""),
            usage=usage,
            model=payload["model"],
            finish_reason=finish_reason,
            raw=data,
        )

    async def stream(
        self,
        *,
        prompt: str,
        system: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        num_ctx: int | None = None,
        timeout_s: float | None = None,
        extra_options: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        async def _iter() -> AsyncIterator[str]:
            client = await self._get_client()
            payload = self._build_payload(
                prompt=prompt, system=system, json_schema=None,
                model=model, temperature=temperature, max_tokens=max_tokens,
                num_ctx=num_ctx, stream=True, extra_options=extra_options,
            )
            started = time.monotonic()
            async with self._get_sem():
                try:
                    timeout = httpx.Timeout(timeout_s or self._timeout_s, connect=10.0)
                    async with client.stream(
                        "POST", f"{self._base_url}/api/generate",
                        json=payload, timeout=timeout,
                    ) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line:
                                continue
                            chunk = json.loads(line)
                            token = chunk.get("response", "")
                            if token:
                                yield token
                            if chunk.get("done"):
                                elapsed = time.monotonic() - started
                                logger.info(
                                    "llm_stream_done", provider=self.name,
                                    model=payload["model"],
                                    elapsed_s=round(elapsed, 2),
                                    input_tokens=chunk.get("prompt_eval_count"),
                                    output_tokens=chunk.get("eval_count"),
                                    finish_reason=chunk.get("done_reason"),
                                )
                                break
                except httpx.TimeoutException as exc:
                    raise LLMTimeoutError("Ollama stream timed out") from exc
                except httpx.HTTPStatusError as exc:
                    raise self._map_http_error(exc) from exc
                except httpx.HTTPError as exc:
                    raise LLMProviderError(f"Ollama stream transport error: {exc}") from exc

        return _iter()

    async def health_check(self) -> bool:
        try:
            client = await self._get_client()
            resp = await client.get(f"{self._base_url}/api/tags", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
