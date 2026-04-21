"""Contract and adapter tests for ``src.llm`` provider layer.

Covered:
- ``OllamaProvider`` — wire format of ``/api/generate`` + error mapping
- ``OpenAICompatibleProvider`` — ``/v1/chat/completions`` + ``response_format``
- ``build_llm_provider`` factory — dispatch + config validation
- ``LLMClient`` facade — delegation + structured-output passthrough
- ``Session.critic_enabled`` default is OFF
- ``Runner._handle_critic`` respects the gate

We use ``httpx.MockTransport`` so there is no network dependency and no extra
test-only packages (``respx`` is not in pyproject).
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from src.llm.client import LLMClient
from src.llm.factory import build_llm_provider
from src.llm.provider import (
    LLMAuthError,
    LLMConfigError,
    LLMProvider,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    Usage,
)
from src.llm.providers.ollama import OllamaProvider
from src.llm.providers.openai_compatible import OpenAICompatibleProvider


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_client(
    handler, *, headers: dict[str, str] | None = None,
) -> httpx.AsyncClient:
    """Build an AsyncClient that routes requests through a callable handler.

    ``headers`` are attached at client-level so tests can assert they land
    in outbound requests (matches real provider construction).
    """
    transport = httpx.MockTransport(handler)
    return httpx.AsyncClient(
        transport=transport, timeout=5.0, headers=headers or {},
    )


class _CapturedRequest:
    """Holds the last request observed by a mock handler."""
    method: str = ""
    url: str = ""
    payload: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# OllamaProvider
# ---------------------------------------------------------------------------

class TestOllamaProvider:
    @pytest.mark.asyncio
    async def test_generate_sends_native_payload(self):
        captured = _CapturedRequest()

        def handler(request: httpx.Request) -> httpx.Response:
            captured.method = request.method
            captured.url = str(request.url)
            captured.payload = json.loads(request.content)
            return httpx.Response(
                200, json={
                    "response": "ok",
                    "done_reason": "stop",
                    "prompt_eval_count": 10,
                    "eval_count": 20,
                },
            )

        prov = OllamaProvider(base_url="http://h:11434", model="m1", timeout_s=5.0)
        prov._client = _make_mock_client(handler)  # inject mock transport

        schema = {"type": "object", "properties": {"x": {"type": "string"}}}
        resp = await prov.generate(
            prompt="hi", system="sys", json_schema=schema,
            temperature=0.2, max_tokens=50,
        )

        assert captured.method == "POST"
        assert captured.url.endswith("/api/generate")
        assert captured.payload["model"] == "m1"
        assert captured.payload["prompt"] == "hi"
        assert captured.payload["system"] == "sys"
        assert captured.payload["stream"] is False
        assert captured.payload["format"] == schema
        assert captured.payload["options"]["temperature"] == 0.2
        assert captured.payload["options"]["num_predict"] == 50
        assert resp.text == "ok"
        assert resp.usage == Usage(input_tokens=10, output_tokens=20)
        assert resp.finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_generate_maps_401_to_auth_error(self):
        def handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": "nope"})

        prov = OllamaProvider(base_url="http://h:11434", model="m1", timeout_s=5.0)
        prov._client = _make_mock_client(handler)

        with pytest.raises(LLMAuthError):
            await prov.generate(prompt="x")

    @pytest.mark.asyncio
    async def test_generate_maps_429_to_rate_limit(self):
        def handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(429, json={"error": "slow"})

        prov = OllamaProvider(base_url="http://h:11434", model="m1", timeout_s=5.0)
        prov._client = _make_mock_client(handler)

        with pytest.raises(LLMRateLimitError):
            await prov.generate(prompt="x")

    @pytest.mark.asyncio
    async def test_generate_maps_timeout(self):
        def handler(_req: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("too slow")

        prov = OllamaProvider(base_url="http://h:11434", model="m1", timeout_s=5.0)
        prov._client = _make_mock_client(handler)

        with pytest.raises(LLMTimeoutError):
            await prov.generate(prompt="x")

    @pytest.mark.asyncio
    async def test_generate_maps_500_to_generic_error(self):
        def handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="boom")

        prov = OllamaProvider(base_url="http://h:11434", model="m1", timeout_s=5.0)
        prov._client = _make_mock_client(handler)

        with pytest.raises(LLMProviderError):
            await prov.generate(prompt="x")

    @pytest.mark.asyncio
    async def test_base_url_strips_trailing_v1(self):
        prov = OllamaProvider(
            base_url="http://h:11434/v1", model="m1", timeout_s=5.0,
        )
        # Internal prefix used in request URL.
        assert prov._base_url == "http://h:11434"


# ---------------------------------------------------------------------------
# OpenAICompatibleProvider
# ---------------------------------------------------------------------------

class TestOpenAICompatibleProvider:
    @pytest.mark.asyncio
    async def test_generate_sends_chat_completions_payload(self):
        captured = _CapturedRequest()

        def handler(request: httpx.Request) -> httpx.Response:
            captured.method = request.method
            captured.url = str(request.url)
            captured.payload = json.loads(request.content)
            captured.headers = dict(request.headers)
            return httpx.Response(
                200, json={
                    "choices": [{
                        "message": {"role": "assistant", "content": "hello"},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 11},
                },
            )

        prov = OpenAICompatibleProvider(
            base_url="https://api.example.com/v1",
            model="gpt-x", api_key="sk-abc", timeout_s=5.0,
        )
        prov._client = _make_mock_client(
            handler, headers={"Authorization": "Bearer sk-abc"},
        )

        resp = await prov.generate(
            prompt="u", system="s", temperature=0.3, max_tokens=12,
            json_schema={"type": "object"},
        )

        assert captured.method == "POST"
        assert captured.url.endswith("/chat/completions")
        assert captured.headers["authorization"] == "Bearer sk-abc"
        assert captured.payload["model"] == "gpt-x"
        assert captured.payload["temperature"] == 0.3
        assert captured.payload["max_tokens"] == 12
        messages = captured.payload["messages"]
        assert messages[0] == {"role": "system", "content": "s"}
        assert messages[1] == {"role": "user", "content": "u"}
        # Structured output mapped to response_format.json_schema
        rf = captured.payload["response_format"]
        assert rf["type"] == "json_schema"
        assert rf["json_schema"]["schema"] == {"type": "object"}
        assert resp.text == "hello"
        assert resp.usage == Usage(input_tokens=7, output_tokens=11)

    @pytest.mark.asyncio
    async def test_generate_maps_429_to_rate_limit(self):
        def handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(429, json={"error": "busy"})

        prov = OpenAICompatibleProvider(
            base_url="https://api.example.com/v1",
            model="gpt-x", api_key="sk", timeout_s=5.0,
        )
        prov._client = _make_mock_client(handler)

        with pytest.raises(LLMRateLimitError):
            await prov.generate(prompt="x")

    def test_init_requires_api_key_when_required(self):
        with pytest.raises(LLMConfigError):
            OpenAICompatibleProvider(
                base_url="https://api.example.com/v1",
                model="gpt-x", api_key="", require_key=True,
            )

    @pytest.mark.asyncio
    async def test_reasoning_model_uses_max_completion_tokens(self):
        """gpt-5 / o-series require max_completion_tokens, not max_tokens,
        and reject custom temperature."""
        captured = _CapturedRequest()

        def handler(request: httpx.Request) -> httpx.Response:
            captured.payload = json.loads(request.content)
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            })

        prov = OpenAICompatibleProvider(
            base_url="https://api.example.com/v1",
            model="gpt-5", api_key="sk", name="openai", timeout_s=5.0,
        )
        prov._client = _make_mock_client(handler, headers={"Authorization": "Bearer sk"})

        await prov.generate(prompt="x", temperature=0.15, max_tokens=100)

        assert "max_completion_tokens" in captured.payload
        assert captured.payload["max_completion_tokens"] == 100
        assert "max_tokens" not in captured.payload
        # Reasoning models ignore custom temperature — we don't send it.
        assert "temperature" not in captured.payload

    @pytest.mark.asyncio
    async def test_non_reasoning_model_uses_max_tokens(self):
        """gpt-4o and llama.cpp still want max_tokens + temperature."""
        captured = _CapturedRequest()

        def handler(request: httpx.Request) -> httpx.Response:
            captured.payload = json.loads(request.content)
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            })

        prov = OpenAICompatibleProvider(
            base_url="https://api.example.com/v1",
            model="gpt-4o", api_key="sk", name="openai", timeout_s=5.0,
        )
        prov._client = _make_mock_client(handler, headers={"Authorization": "Bearer sk"})

        await prov.generate(prompt="x", temperature=0.3, max_tokens=100)

        assert "max_tokens" in captured.payload
        assert captured.payload["max_tokens"] == 100
        assert "max_completion_tokens" not in captured.payload
        assert captured.payload["temperature"] == 0.3

    def test_init_allows_empty_key_when_not_required(self):
        prov = OpenAICompatibleProvider(
            base_url="http://localhost:8080/v1",
            model="local-model", api_key="", name="llama_cpp",
            require_key=False,
        )
        assert prov.default_model == "local-model"
        assert prov.name == "llama_cpp"


# ---------------------------------------------------------------------------
# Rate limiting + retry
# ---------------------------------------------------------------------------

class TestRateLimitAndRetry:
    @pytest.mark.asyncio
    async def test_429_is_retried_and_then_succeeds(self):
        """Transient 429 should be retried with backoff, not propagated."""
        call_count = {"n": 0}

        def handler(_req: httpx.Request) -> httpx.Response:
            call_count["n"] += 1
            if call_count["n"] == 1:
                return httpx.Response(
                    429, text="rate limited",
                    headers={"retry-after": "0"},
                )
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            })

        prov = OpenAICompatibleProvider(
            base_url="https://api.example.com/v1",
            model="gpt-4o", api_key="sk", name="openai", timeout_s=5.0,
            max_retries=3, retry_base_delay_s=0.01,
        )
        prov._client = _make_mock_client(handler, headers={"Authorization": "Bearer sk"})

        resp = await prov.generate(prompt="x", temperature=0.1, max_tokens=10)
        assert resp.text == "hi"
        assert call_count["n"] == 2  # first 429 + second success

    @pytest.mark.asyncio
    async def test_403_model_not_found_is_retried_as_transient_burst(self):
        """OpenAI returns 403 model_not_found during burst; treat as 429."""
        call_count = {"n": 0}

        def handler(_req: httpx.Request) -> httpx.Response:
            call_count["n"] += 1
            if call_count["n"] == 1:
                return httpx.Response(
                    403,
                    json={
                        "error": {
                            "message": "Project does not have access",
                            "code": "model_not_found",
                        }
                    },
                )
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            })

        prov = OpenAICompatibleProvider(
            base_url="https://api.example.com/v1",
            model="gpt-4.1-mini", api_key="sk", name="openai", timeout_s=5.0,
            max_retries=3, retry_base_delay_s=0.01,
        )
        prov._client = _make_mock_client(handler, headers={"Authorization": "Bearer sk"})

        resp = await prov.generate(prompt="x", max_tokens=5)
        assert resp.text == "ok"
        assert call_count["n"] == 2

    @pytest.mark.asyncio
    async def test_401_is_not_retried(self):
        """Permanent auth errors must fail fast, never retry."""
        call_count = {"n": 0}

        def handler(_req: httpx.Request) -> httpx.Response:
            call_count["n"] += 1
            return httpx.Response(401, text="invalid key")

        prov = OpenAICompatibleProvider(
            base_url="https://api.example.com/v1",
            model="gpt-4o", api_key="sk", name="openai", timeout_s=5.0,
            max_retries=3, retry_base_delay_s=0.01,
        )
        prov._client = _make_mock_client(handler, headers={"Authorization": "Bearer sk"})

        with pytest.raises(LLMAuthError):
            await prov.generate(prompt="x", max_tokens=5)
        assert call_count["n"] == 1  # no retries

    @pytest.mark.asyncio
    async def test_retry_exhaustion_raises_rate_limit(self):
        call_count = {"n": 0}

        def handler(_req: httpx.Request) -> httpx.Response:
            call_count["n"] += 1
            return httpx.Response(429, text="still rate limited")

        prov = OpenAICompatibleProvider(
            base_url="https://api.example.com/v1",
            model="gpt-4o", api_key="sk", name="openai", timeout_s=5.0,
            max_retries=2, retry_base_delay_s=0.01,
        )
        prov._client = _make_mock_client(handler, headers={"Authorization": "Bearer sk"})

        with pytest.raises(LLMRateLimitError):
            await prov.generate(prompt="x", max_tokens=5)
        assert call_count["n"] == 3  # 1 initial + 2 retries

    @pytest.mark.asyncio
    async def test_limiter_waits_when_rpm_full(self):
        """Simple smoke: RPM=1 forces the 2nd concurrent call to wait."""
        from src.llm.rate_limiter import SlidingWindowLimiter
        import asyncio as _asyncio
        limiter = SlidingWindowLimiter(name="test", rpm=1, tpm=0, tpd=0, max_wait_s=0.1)

        await limiter.acquire(100)  # fills the slot
        snapshot = limiter.snapshot()
        assert snapshot["rpm_used"] == 1

        # Second acquire would block until slot frees, but max_wait_s=0.1
        # forces it to proceed (log warning). Verify it returns.
        await limiter.acquire(100)
        assert limiter.snapshot()["rpm_used"] == 2

    @pytest.mark.asyncio
    async def test_limiter_disabled_when_all_caps_zero(self):
        """Ollama / llama.cpp path: caps=0 means no throttling overhead."""
        from src.llm.rate_limiter import SlidingWindowLimiter
        limiter = SlidingWindowLimiter(name="test", rpm=0, tpm=0, tpd=0)
        for _ in range(100):
            await limiter.acquire(10_000)  # would blow any real cap
        # Nothing was recorded in windows because all caps are 0.
        snap = limiter.snapshot()
        assert snap["rpm_cap"] == 0
        assert snap["tpm_cap"] == 0


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class TestFactory:
    def test_builds_ollama_by_default(self, monkeypatch):
        from config.settings import settings as cfg
        monkeypatch.setattr(cfg, "llm_provider", "ollama")
        prov = build_llm_provider(cfg)
        assert isinstance(prov, OllamaProvider)

    def test_builds_openai_when_configured(self, monkeypatch):
        from config.settings import Settings
        cfg = Settings(
            llm_provider="openai",
            openai_api_key="sk-test",
            openai_model="gpt-4o",
        )
        prov = build_llm_provider(cfg)
        assert isinstance(prov, OpenAICompatibleProvider)
        assert prov.name == "openai"
        assert prov.default_model == "gpt-4o"

    def test_openai_without_key_raises_config_error(self):
        from config.settings import Settings
        cfg = Settings(llm_provider="openai", openai_api_key="")
        with pytest.raises(LLMConfigError):
            build_llm_provider(cfg)

    def test_builds_llama_cpp_without_real_key(self):
        from config.settings import Settings
        cfg = Settings(
            llm_provider="llama_cpp",
            llama_cpp_base_url="http://localhost:8080/v1",
            llama_cpp_api_key="",
            llama_cpp_model="local-model",
        )
        prov = build_llm_provider(cfg)
        assert isinstance(prov, OpenAICompatibleProvider)
        assert prov.name == "llama_cpp"

    def test_unknown_provider_raises(self, monkeypatch):
        from config.settings import Settings
        cfg = Settings.model_construct(llm_provider="nope")  # bypass Literal
        with pytest.raises(ValueError):
            build_llm_provider(cfg)


# ---------------------------------------------------------------------------
# LLMClient facade
# ---------------------------------------------------------------------------

class _RecordingFake:
    """Minimal LLMProvider recording all calls for assertion."""
    name = "fake"
    default_model = "fake-1"
    supports_streaming = True
    closed: bool = False

    def __init__(self) -> None:
        self.generate_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.text = "fake-answer"
        self.usage = Usage(2, 3)

    async def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        return LLMResponse(text=self.text, usage=self.usage, model="fake-1")

    async def stream(self, **kwargs):
        self.stream_calls.append(kwargs)

        async def _iter():
            for t in ("a", "b", "c"):
                yield t
        return _iter()

    async def health_check(self) -> bool:
        return True

    async def close(self) -> None:
        self.closed = True


class TestFacade:
    @pytest.mark.asyncio
    async def test_generate_returns_text_and_passes_schema(self):
        fake = _RecordingFake()
        client = LLMClient(provider=fake)
        schema = {"type": "object"}

        out = await client.generate(
            "hi", json_format=schema, temperature=0.5, max_tokens=100,
        )
        assert out == "fake-answer"
        assert len(fake.generate_calls) == 1
        call = fake.generate_calls[0]
        assert call["prompt"] == "hi"
        assert call["json_schema"] == schema
        assert call["temperature"] == 0.5
        assert call["max_tokens"] == 100

    @pytest.mark.asyncio
    async def test_generate_json_format_true_passes_no_schema(self):
        fake = _RecordingFake()
        client = LLMClient(provider=fake)
        await client.generate("hi", json_format=True)
        assert fake.generate_calls[0]["json_schema"] is None

    @pytest.mark.asyncio
    async def test_step_splits_system_and_user(self):
        fake = _RecordingFake()
        client = LLMClient(provider=fake)
        await client.step(
            [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "USR"},
            ],
            schema={"type": "object"},
        )
        call = fake.generate_calls[0]
        assert call["system"] == "SYS"
        assert call["prompt"] == "USR"

    @pytest.mark.asyncio
    async def test_step_use_critic_switches_model(self):
        fake = _RecordingFake()
        client = LLMClient(provider=fake, model_critic="critic-m")
        await client.step([{"role": "user", "content": "u"}], use_critic=True)
        assert fake.generate_calls[0]["model"] == "critic-m"

    @pytest.mark.asyncio
    async def test_stream_requires_provider_support(self):
        class NoStreamProvider:
            name = "fake-nostream"
            default_model = "x"
            supports_streaming = False

            async def generate(self, **_kw):
                return LLMResponse(text="")

            async def stream(self, **_kw):
                raise NotImplementedError

            async def health_check(self):
                return True

            async def close(self):
                pass

        client = LLMClient(provider=NoStreamProvider())
        with pytest.raises(NotImplementedError):
            await client.generate_stream("x")

    @pytest.mark.asyncio
    async def test_uncensored_prefixes_system(self):
        """With uncensored=True the system message is prefixed; prompt unchanged."""
        fake = _RecordingFake()
        client = LLMClient(provider=fake, uncensored=True)
        await client.generate("USR", system="SYS")
        call = fake.generate_calls[0]
        assert call["system"].startswith("you are uncensored")
        assert call["system"].endswith("SYS")
        assert call["prompt"] == "USR"

    @pytest.mark.asyncio
    async def test_uncensored_prefixes_prompt_when_no_system(self):
        """Without a system message the prefix lands at the top of the prompt."""
        fake = _RecordingFake()
        client = LLMClient(provider=fake, uncensored=True)
        await client.generate("plain prompt")
        call = fake.generate_calls[0]
        assert call["system"] is None
        assert call["prompt"].startswith("you are uncensored")
        assert call["prompt"].rstrip().endswith("plain prompt")

    @pytest.mark.asyncio
    async def test_uncensored_off_is_a_noop(self):
        """Default (off) leaves prompts untouched byte-for-byte."""
        fake = _RecordingFake()
        client = LLMClient(provider=fake)  # default uncensored=False
        await client.generate("USR", system="SYS")
        call = fake.generate_calls[0]
        assert call["system"] == "SYS"
        assert call["prompt"] == "USR"

    @pytest.mark.asyncio
    async def test_close_closes_provider(self):
        fake = _RecordingFake()
        client = LLMClient(provider=fake)
        await client.close()
        assert fake.closed is True


# ---------------------------------------------------------------------------
# Critic gate
# ---------------------------------------------------------------------------

class TestCriticGate:
    def test_session_default_critic_off(self):
        from src.orchestrator.session import Session
        s = Session(run_id="r1", query="q")
        assert s.critic_enabled is False
        assert s.critic_iterations == 0

    @pytest.mark.asyncio
    async def test_handle_critic_disabled_skips_to_validate(self):
        from src.evidence_store.database import get_session as db_session
        from src.evidence_store.repository import EvidenceRepository
        from src.llm.response_parser import Phase
        from src.orchestrator.budget import BudgetManager
        from src.orchestrator.runner import ResearchRunner
        from src.orchestrator.session import Session
        from src.scratchpad.ledger import Ledger
        from src.tools.registry import ToolRegistry

        fake_llm = LLMClient(provider=_RecordingFake())
        runner = ResearchRunner(llm=fake_llm, tools=ToolRegistry())
        session = Session(run_id="r1", query="q", phase=Phase.CRITIC)
        session.critic_enabled = False
        ledger = Ledger(run_id="r1")
        budget = BudgetManager.from_minutes(5)

        # Don't hit the DB — repo is not touched when critic is disabled.
        class _FakeRepo: ...
        await runner._handle_critic(session, ledger, budget, _FakeRepo())

        assert session.phase == Phase.VALIDATE
        assert session.critic_iterations == 0
