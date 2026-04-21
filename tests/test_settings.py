"""Unit tests for config/settings.py — Config layer."""

from __future__ import annotations

import os

import pytest


def _pure_defaults():
    """Instantiate Settings while ignoring the repo's .env file so the tests
    exercise the static defaults declared in ``config/settings.py``."""
    from config.settings import Settings
    return Settings(_env_file=None)


class TestSettingsDefaults:
    """Verify static default values are sensible (ignoring .env overrides)."""

    def test_llm_provider_defaults_to_ollama(self):
        s = _pure_defaults()
        assert s.llm_provider == "ollama"

    def test_llm_defaults(self):
        s = _pure_defaults()
        # Ollama native endpoint; no /v1 suffix by default.
        assert s.llm_base_url == "http://localhost:11434"
        assert s.llm_model_main == "researchcore-main"
        # Critic model defaults to the main model; override via env when a
        # dedicated critic model is configured.
        assert s.llm_model_critic == "researchcore-main"
        assert 0 < s.llm_temperature < 1
        assert s.llm_max_tokens > 0
        assert s.llm_timeout_seconds > 0

    def test_secret_defaults_are_empty(self):
        """API keys must default to empty strings — never commit credentials."""
        s = _pure_defaults()
        assert s.serper_api_key == ""
        assert s.zyte_api_key == ""
        assert s.openai_api_key == ""
        assert s.api_token == ""
        assert s.llm_api_token == ""

    def test_critic_defaults_off(self):
        s = _pure_defaults()
        assert s.critic_enabled_default is False
        assert s.critic_max_iterations >= 1

    def test_recovery_defaults(self):
        s = _pure_defaults()
        assert s.max_parse_failures >= 1
        assert s.max_tool_failures >= 1
        assert s.max_evidence_steps >= 1
        assert s.max_phase_steps > s.max_evidence_steps

    def test_degradation_thresholds_ordered(self):
        s = _pure_defaults()
        assert s.degradation_wide_search > s.degradation_gap_closing
        assert s.degradation_gap_closing > s.degradation_strongest_only
        assert s.degradation_strongest_only > 0

    def test_phase_tools_has_all_phases(self):
        s = _pure_defaults()
        expected = {
            "INTAKE", "PLAN", "EVIDENCE_GATHERING", "ANALYSIS",
            "VERIFY", "SYNTHESIZE", "CRITIC", "VALIDATE", "FINALIZE", "TIMEOUT_FINALIZE",
        }
        assert set(s.phase_tools.keys()) == expected

    def test_phase_tools_evidence_gathering_has_search(self):
        s = _pure_defaults()
        eg_tools = s.phase_tools["EVIDENCE_GATHERING"]
        assert "web_search" in eg_tools
        assert "web_fetch" in eg_tools

    def test_artifacts_path(self):
        s = _pure_defaults()
        assert s.artifacts_path.name == "artifacts"


class TestSettingsEnvOverride:
    """Verify env var overrides work (via RC_ prefix)."""

    def test_override_max_parse_failures(self, monkeypatch):
        monkeypatch.setenv("RC_MAX_PARSE_FAILURES", "7")
        from config.settings import Settings
        s = Settings()
        assert s.max_parse_failures == 7

    def test_override_llm_temperature(self, monkeypatch):
        monkeypatch.setenv("RC_LLM_TEMPERATURE", "0.42")
        from config.settings import Settings
        s = Settings()
        assert s.llm_temperature == 0.42
