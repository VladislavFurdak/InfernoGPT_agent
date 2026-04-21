"""LLM provider abstraction.

Defines the contract any LLM backend must implement (Ollama, OpenAI, llama.cpp,
a fake for tests, etc.). The orchestrator and callers of ``LLMClient`` depend
on this Protocol — not on any concrete HTTP wire format.

Design notes:
- ``generate`` is the only required method. Streaming is optional: providers
  that don't support it raise ``NotImplementedError`` and callers check
  ``supports_streaming`` before using it.
- ``json_schema`` is the canonical structured-output hint. Each adapter maps
  it to its native format (Ollama ``format`` field, OpenAI ``response_format``).
- ``Usage`` is populated when the provider reports token counts; otherwise the
  fields are zero. Callers must not rely on exact numbers for billing — these
  are advisory metrics used for observability and budget accounting.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class Usage:
    """Token accounting for a single generation call."""
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Result of a single ``generate`` call."""
    text: str
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    finish_reason: str = "stop"   # "stop" | "length" | "content_filter" | "error" | ...
    raw: dict[str, Any] | None = None


# --- Errors ------------------------------------------------------------------

class LLMError(Exception):
    """Base class for provider-side errors."""


class LLMConfigError(LLMError):
    """Raised at provider construction when required config is missing
    (e.g. API key, base URL)."""


class LLMProviderError(LLMError):
    """Transport or HTTP error talking to the backend."""


class LLMTimeoutError(LLMProviderError):
    """The request exceeded the configured timeout."""


class LLMAuthError(LLMProviderError):
    """Backend rejected the credentials (401/403)."""


class LLMRateLimitError(LLMProviderError):
    """Backend rate-limited the request (429)."""


# --- Protocol ----------------------------------------------------------------

@runtime_checkable
class LLMProvider(Protocol):
    """Minimal contract for any LLM backend.

    Adapters: see ``src/llm/providers/ollama.py`` and
    ``src/llm/providers/openai_compatible.py``.
    """

    name: str                    # "ollama" | "openai" | "llama_cpp" | "fake"
    default_model: str           # model used when ``model`` arg is None
    supports_streaming: bool     # whether ``stream`` may be called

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
        """Run a single non-streaming completion and return the full response.

        Args:
            prompt: user-level instruction.
            system: optional system preamble.
            json_schema: when provided, the response is constrained to this
                JSON schema (Ollama ``format`` or OpenAI ``response_format``).
            model: overrides the provider's default model.
            temperature / max_tokens / num_ctx: standard sampling knobs.
                ``num_ctx`` is a hint; providers without context control ignore it.
            timeout_s: per-call timeout override.
            extra_options: provider-specific passthrough (e.g. top_p, seed).
        """
        ...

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
        """Stream response chunks as they arrive. Optional — check
        ``supports_streaming`` first.
        """
        ...

    async def health_check(self) -> bool:
        """Return True if the backend is reachable and ready."""
        ...

    async def close(self) -> None:
        """Release network resources. Idempotent."""
        ...
