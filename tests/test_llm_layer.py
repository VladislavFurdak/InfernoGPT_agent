"""Unit tests for src/llm/ — LLM Interface layer (no network calls)."""

from __future__ import annotations

import pytest

from src.llm.response_parser import Phase
from src.llm.schemas import (
    CRITIC_SCHEMA,
    FINAL_ANSWER_SCHEMA,
    STEP_SCHEMA,
    get_schema_for_phase,
)


class TestSchemas:
    """Verify schema structure and phase mapping."""

    def test_step_schema_has_required_fields(self):
        assert "phase" in STEP_SCHEMA["properties"]
        assert "goal" in STEP_SCHEMA["properties"]
        assert "confidence" in STEP_SCHEMA["properties"]
        assert "done" in STEP_SCHEMA["properties"]

    def test_critic_schema_structure(self):
        assert "verdict" in CRITIC_SCHEMA["properties"]
        assert "scores" in CRITIC_SCHEMA["properties"]
        assert "major_issues" in CRITIC_SCHEMA["properties"]
        assert "fixes" in CRITIC_SCHEMA["properties"]

    def test_final_answer_schema_structure(self):
        assert "answer_text" in FINAL_ANSWER_SCHEMA["properties"]
        assert "claims" in FINAL_ANSWER_SCHEMA["properties"]
        assert "overall_confidence" in FINAL_ANSWER_SCHEMA["properties"]

    @pytest.mark.parametrize("phase", [
        Phase.INTAKE, Phase.PLAN, Phase.EVIDENCE_GATHERING,
        Phase.ANALYSIS, Phase.VERIFY, Phase.SYNTHESIZE,
    ])
    def test_regular_phases_use_step_schema(self, phase):
        assert get_schema_for_phase(phase) is STEP_SCHEMA

    def test_critic_phase_uses_critic_schema(self):
        assert get_schema_for_phase(Phase.CRITIC) is CRITIC_SCHEMA

    def test_finalize_uses_final_schema(self):
        assert get_schema_for_phase(Phase.FINALIZE) is FINAL_ANSWER_SCHEMA

    def test_timeout_finalize_uses_final_schema(self):
        assert get_schema_for_phase(Phase.TIMEOUT_FINALIZE) is FINAL_ANSWER_SCHEMA


class TestPrompts:
    """Verify prompt templates exist and contain examples."""

    def test_all_phases_have_prompts(self):
        from src.llm.prompts import get_system_prompt
        for phase in Phase:
            prompt = get_system_prompt(phase)
            assert isinstance(prompt, str)
            assert len(prompt) > 50, f"Prompt for {phase.value} too short"

    def test_intake_prompt_mentions_json(self):
        from src.llm.prompts import get_system_prompt
        prompt = get_system_prompt(Phase.INTAKE)
        assert "JSON" in prompt or "json" in prompt

    def test_evidence_gathering_prompt_mentions_tools(self):
        from src.llm.prompts import get_system_prompt
        prompt = get_system_prompt(Phase.EVIDENCE_GATHERING)
        assert "web_search" in prompt


class TestContextBuilder:
    """Verify build_context_message assembles context correctly."""

    def test_minimal_context(self):
        from src.llm.prompts import build_context_message
        ctx = build_context_message(
            query="test query", ledger_summaries=[],
            last_tool_result=None, evidence_summary=None, hypotheses=[],
        )
        assert "test query" in ctx

    def test_context_includes_evidence(self):
        from src.llm.prompts import build_context_message
        ctx = build_context_message(
            query="test", ledger_summaries=["sum1"],
            last_tool_result=None, evidence_summary="Evidence: 3 items",
            hypotheses=[],
        )
        assert "Evidence: 3 items" in ctx

    def test_context_includes_budget(self):
        from src.llm.prompts import build_context_message
        ctx = build_context_message(
            query="test", ledger_summaries=[],
            last_tool_result=None, evidence_summary=None,
            hypotheses=[], budget_info="Time: 5m left",
        )
        assert "5m left" in ctx


class TestLLMClientInit:
    """Verify LLMClient facade init (no network)."""

    def test_defaults_to_configured_provider(self):
        """Without explicit provider, LLMClient resolves one via the factory."""
        from src.llm.client import LLMClient
        client = LLMClient()
        # Facade attribute; must be set from the provider's default model.
        assert isinstance(client.model_main, str)
        assert len(client.model_main) > 0
        assert client.provider is not None
        assert client.provider.name in {"ollama", "openai", "llama_cpp", "fake"}

    def test_accepts_injected_provider(self):
        """Tests and alternative embeddings can inject a custom provider."""
        from src.llm.client import LLMClient
        from src.llm.provider import LLMResponse, Usage

        class FakeProvider:
            name = "fake"
            default_model = "fake-1"
            supports_streaming = False

            async def generate(self, **_kw):
                return LLMResponse(text="{}", usage=Usage(1, 2), model="fake-1")

            async def stream(self, **_kw):
                raise NotImplementedError

            async def health_check(self):
                return True

            async def close(self):
                return None

        client = LLMClient(provider=FakeProvider())
        assert client.provider.name == "fake"
        assert client.model_main == "fake-1"

    def test_critic_model_always_set(self):
        """model_critic must resolve to a non-empty string.
        Resolution order: explicit arg > settings.llm_model_critic > model_main.
        """
        from src.llm.client import LLMClient
        from src.llm.provider import LLMResponse

        class FakeProvider:
            name = "fake"
            default_model = "m"
            supports_streaming = False

            async def generate(self, **_kw):
                return LLMResponse(text="{}")

            async def stream(self, **_kw):
                raise NotImplementedError

            async def health_check(self):
                return True

            async def close(self):
                return None

        # Explicit critic model wins.
        client = LLMClient(provider=FakeProvider(), model_critic="explicit-critic")
        assert client.model_critic == "explicit-critic"

        # No explicit critic model: falls back to settings, which defaults to
        # something non-empty. Must never be an empty string.
        client2 = LLMClient(provider=FakeProvider())
        assert isinstance(client2.model_critic, str)
        assert len(client2.model_critic) > 0
