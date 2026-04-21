"""OpenAI-compatible chat-completions adapter.

Works with:
- OpenAI API itself (``https://api.openai.com/v1``);
- llama.cpp ``server`` binary in its default OpenAI-compat mode;
- LM Studio, vLLM, Ollama's own ``/v1`` shim, and any other backend that
  implements ``POST /v1/chat/completions``.

Structured output uses the OpenAI ``response_format: {"type": "json_schema", ...}``
convention. When the backend does not support strict schemas, callers should
fall back to the unstructured text and validate with pydantic.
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
    LLMConfigError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    Usage,
)
from src.llm.rate_limiter import SlidingWindowLimiter
from src.logging_.logger import get_logger

logger = get_logger(__name__)


class OpenAICompatibleProvider:
    """Adapter for any ``POST /v1/chat/completions`` backend.

    ``name`` is set by the factory to discriminate in logs (``openai`` vs
    ``llama_cpp``); behavior is identical otherwise.
    """

    supports_streaming = True

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        name: str = "openai",
        verify_ssl: bool = True,
        timeout_s: float = 300.0,
        require_key: bool = True,
        rpm_limit: int = 0,
        tpm_limit: int = 0,
        tpd_limit: int = 0,
        max_retries: int = 3,
        retry_base_delay_s: float = 2.0,
    ) -> None:
        if require_key and not api_key:
            raise LLMConfigError(
                f"{name} provider requires an API key "
                f"(set RC_OPENAI_API_KEY or RC_LLAMA_CPP_API_KEY)"
            )
        self._base_url = base_url.rstrip("/")
        self.default_model = model
        self.name = name
        self._timeout_s = timeout_s
        self._verify_ssl = verify_ssl
        self._headers: dict[str, str] = {
            "Content-Type": "application/json",
        }
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._client: httpx.AsyncClient | None = None
        self._limiter = SlidingWindowLimiter(
            name=name, rpm=rpm_limit, tpm=tpm_limit, tpd=tpd_limit,
        )
        self._max_retries = max(0, max_retries)
        self._retry_base = max(0.1, retry_base_delay_s)

    # ---- rate-limit helpers -------------------------------------------------

    @staticmethod
    def _estimate_tokens(prompt: str, system: str | None, max_out: int | None) -> int:
        """Rough token count for limiter reservation (1 token ≈ 4 chars is
        the OpenAI rule of thumb; good enough for throttling purposes)."""
        chars = len(prompt or "") + len(system or "")
        return max(1, chars // 4) + int(max_out or 1024)

    def rate_limit_snapshot(self) -> dict:
        """For /health/services diagnostics."""
        return self._limiter.snapshot()

    # -- internals --------------------------------------------------------

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout_s, connect=10.0),
                headers=self._headers,
                verify=self._verify_ssl,
            )
        return self._client

    @staticmethod
    def _build_messages(prompt: str, system: str | None) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return messages

    @staticmethod
    def _response_format(json_schema: dict | None) -> dict | None:
        if json_schema is None:
            return None
        # Accept either {"name": ..., "schema": ...} (already shaped) or a bare schema.
        if "schema" in json_schema and "name" in json_schema:
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": json_schema["name"],
                    "schema": json_schema["schema"],
                    "strict": json_schema.get("strict", False),
                },
            }
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "response",
                "schema": json_schema,
                "strict": False,
            },
        }

    @staticmethod
    def _is_reasoning_model(model: str) -> bool:
        """Reasoning-series OpenAI models (o1/o3/o4/gpt-5 families).

        These models:
        - require ``max_completion_tokens`` instead of the deprecated ``max_tokens``,
        - only support the default ``temperature=1`` (custom values are rejected).
        """
        m = (model or "").lower()
        return (
            m.startswith("o1")
            or m.startswith("o3")
            or m.startswith("o4")
            or m.startswith("gpt-5")
        )

    def _build_payload(
        self,
        *,
        prompt: str,
        system: str | None,
        json_schema: dict | None,
        model: str | None,
        temperature: float | None,
        max_tokens: int | None,
        stream: bool,
        extra_options: dict[str, Any] | None,
    ) -> dict[str, Any]:
        effective_model = model or self.default_model
        payload: dict[str, Any] = {
            "model": effective_model,
            "messages": self._build_messages(prompt, system),
            "stream": stream,
        }

        is_reasoning = self.name == "openai" and self._is_reasoning_model(effective_model)

        # Reasoning models reject custom temperature; only the llama.cpp /
        # non-reasoning paths accept it.
        if temperature is not None and not is_reasoning:
            payload["temperature"] = temperature

        # OpenAI deprecated ``max_tokens`` for reasoning models in favor of
        # ``max_completion_tokens``. llama.cpp & older chat models still want
        # ``max_tokens``.
        if max_tokens is not None:
            if is_reasoning:
                payload["max_completion_tokens"] = max_tokens
            else:
                payload["max_tokens"] = max_tokens

        rf = self._response_format(json_schema)
        if rf is not None:
            payload["response_format"] = rf
        if extra_options:
            payload.update(extra_options)
        return payload

    @staticmethod
    def _map_http_error(exc: httpx.HTTPStatusError) -> LLMProviderError:
        status = exc.response.status_code
        # Streaming responses don't auto-read their body; accessing .text
        # before aread() raises httpx.ResponseNotRead. Guard so error mapping
        # still works when the callers forget to pre-read the body.
        try:
            body = exc.response.text[:300]
        except httpx.ResponseNotRead:
            body = "<streaming body not read>"
        # 403 model_not_found sometimes appears during burst load instead of
        # the expected 429 — treat as rate-limit so retry kicks in.
        if status == 403 and "model_not_found" in body:
            return LLMRateLimitError(
                f"OpenAI-compatible {status} (treated as burst-limit): {body}"
            )
        if status in (401, 403):
            return LLMAuthError(f"OpenAI-compatible auth error {status}: {body}")
        if status == 429:
            return LLMRateLimitError(f"OpenAI-compatible rate-limited: {body}")
        return LLMProviderError(f"OpenAI-compatible HTTP {status}: {body}")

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
        num_ctx: int | None = None,  # ignored by OpenAI-compatible backends
        timeout_s: float | None = None,
        extra_options: dict[str, Any] | None = None,
    ) -> LLMResponse:
        del num_ctx  # context window is controlled server-side here

        client = await self._get_client()
        payload = self._build_payload(
            prompt=prompt, system=system, json_schema=json_schema,
            model=model, temperature=temperature, max_tokens=max_tokens,
            stream=False, extra_options=extra_options,
        )
        est = self._estimate_tokens(prompt, system, max_tokens)

        attempt = 0
        while True:
            await self._limiter.acquire(est)
            started = time.monotonic()
            try:
                timeout = httpx.Timeout(timeout_s or self._timeout_s, connect=10.0)
                resp = await client.post(
                    f"{self._base_url}/chat/completions", json=payload, timeout=timeout,
                )
                resp.raise_for_status()
            except httpx.TimeoutException as exc:
                elapsed = time.monotonic() - started
                logger.error("llm_call_timeout", provider=self.name,
                             model=payload["model"], elapsed_s=round(elapsed, 2))
                raise LLMTimeoutError("OpenAI-compatible request timed out") from exc
            except httpx.HTTPStatusError as exc:
                mapped = self._map_http_error(exc)
                # Transient: rate limit / burst 403 model_not_found → retry with backoff
                if isinstance(mapped, LLMRateLimitError) and attempt < self._max_retries:
                    delay = self._retry_base * (2 ** attempt)
                    # Honour Retry-After if the server sent it.
                    retry_after = exc.response.headers.get("retry-after")
                    if retry_after:
                        try:
                            delay = max(delay, float(retry_after))
                        except ValueError:
                            pass
                    logger.warning(
                        "llm_retry_after_rate_limit",
                        provider=self.name,
                        model=payload["model"],
                        status=exc.response.status_code,
                        attempt=attempt + 1,
                        max_retries=self._max_retries,
                        delay_s=round(delay, 2),
                    )
                    attempt += 1
                    await asyncio.sleep(delay)
                    continue
                raise mapped from exc
            except httpx.HTTPError as exc:
                raise LLMProviderError(f"OpenAI-compatible transport error: {exc}") from exc

            # Happy path — parse and reconcile real token usage back into the limiter.
            data = resp.json()
            elapsed = time.monotonic() - started
            choice = (data.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            text = message.get("content") or ""
            finish_reason = choice.get("finish_reason") or "stop"

            usage_raw = data.get("usage") or {}
            usage = Usage(
                input_tokens=int(usage_raw.get("prompt_tokens") or 0),
                output_tokens=int(usage_raw.get("completion_tokens") or 0),
            )
            # Patch the limiter with actual token usage so future windows
            # reflect reality rather than the pre-call estimate.
            await self._limiter.record(usage.total_tokens)

            logger.info(
                "llm_call",
                provider=self.name,
                model=payload["model"],
                elapsed_s=round(elapsed, 2),
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                finish_reason=finish_reason,
                retries=attempt,
            )
            if finish_reason == "length":
                logger.warning("llm_truncated", provider=self.name,
                               model=payload["model"], output_tokens=usage.output_tokens)
            return LLMResponse(
                text=text,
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
        del num_ctx

        async def _iter() -> AsyncIterator[str]:
            client = await self._get_client()
            payload = self._build_payload(
                prompt=prompt, system=system, json_schema=None,
                model=model, temperature=temperature, max_tokens=max_tokens,
                stream=True, extra_options=extra_options,
            )
            started = time.monotonic()
            try:
                timeout = httpx.Timeout(timeout_s or self._timeout_s, connect=10.0)
                async with client.stream(
                    "POST", f"{self._base_url}/chat/completions",
                    json=payload, timeout=timeout,
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line.removeprefix("data:").strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        delta = ((chunk.get("choices") or [{}])[0]
                                 .get("delta") or {})
                        token = delta.get("content")
                        if token:
                            yield token
                elapsed = time.monotonic() - started
                logger.info(
                    "llm_stream_done", provider=self.name,
                    model=payload["model"], elapsed_s=round(elapsed, 2),
                )
            except httpx.TimeoutException as exc:
                raise LLMTimeoutError("OpenAI-compatible stream timed out") from exc
            except httpx.HTTPStatusError as exc:
                # For streaming responses the body is lazy — pre-read it so
                # _map_http_error can inspect .text for proper classification
                # (rate-limit vs auth vs model_not_found).
                try:
                    await exc.response.aread()
                except Exception:
                    pass
                raise self._map_http_error(exc) from exc
            except httpx.HTTPError as exc:
                raise LLMProviderError(
                    f"OpenAI-compatible stream transport error: {exc}"
                ) from exc

        return _iter()

    async def health_check(self) -> bool:
        try:
            client = await self._get_client()
            resp = await client.get(f"{self._base_url}/models", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
