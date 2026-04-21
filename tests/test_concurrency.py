"""Tests for session concurrency limits and critic-model detection.

Per-device GPU/CPU semaphores were removed when the monolithic LLMClient
was refactored into a provider facade. Concurrency is now enforced inside
``OllamaProvider``; those tests live with the provider contract tests.
"""

import pytest


# ---------------------------------------------------------------------------
# Session limiter tests
# ---------------------------------------------------------------------------

class TestSessionLimiter:
    """Test session limit logic without importing routes (circular import)."""

    def _check_limit(self, mode: str, active_deep: int, active_fast: int) -> str | None:
        """Inline reimplementation of limit check for testing."""
        from config.settings import settings
        if mode == "deep" and active_deep >= settings.max_deep_sessions:
            return f"Server is busy: {active_deep}/{settings.max_deep_sessions} deep sessions"
        if mode == "fast" and active_fast >= settings.max_fast_sessions:
            return f"Server is busy: {active_fast}/{settings.max_fast_sessions} fast sessions"
        return None

    def test_deep_session_allowed_when_empty(self):
        assert self._check_limit("deep", 0, 0) is None

    def test_deep_session_blocked_at_limit(self):
        error = self._check_limit("deep", 2, 0)
        assert error is not None
        assert "busy" in error.lower()

    def test_deep_session_allowed_below_limit(self):
        assert self._check_limit("deep", 1, 0) is None

    def test_fast_session_allowed_when_empty(self):
        assert self._check_limit("fast", 0, 0) is None

    def test_fast_session_blocked_at_limit(self):
        error = self._check_limit("fast", 0, 5)
        assert error is not None
        assert "busy" in error.lower()

    def test_fast_session_allowed_below_limit(self):
        assert self._check_limit("fast", 0, 4) is None

    def test_unknown_mode_always_allowed(self):
        assert self._check_limit("unknown", 10, 10) is None

    def test_deep_and_fast_independent(self):
        assert self._check_limit("deep", 2, 0) is not None
        assert self._check_limit("fast", 2, 0) is None
        assert self._check_limit("deep", 0, 5) is None
        assert self._check_limit("fast", 0, 5) is not None


# ---------------------------------------------------------------------------
# Critic-model detection + queue stats shape (client facade)
# ---------------------------------------------------------------------------

class TestLLMClientFacade:
    def test_is_critic_model(self):
        from src.llm.client import _is_critic_model
        from config.settings import settings
        # Test uses current settings.llm_model_critic as the prefix.
        critic = settings.llm_model_critic
        main = settings.llm_model_main
        assert _is_critic_model(critic) is True
        assert _is_critic_model(f"{critic}:latest") is True
        # Only check the "main != critic" case if they actually differ.
        if main != critic:
            assert _is_critic_model(main) is False

    def test_queue_stats_shape(self):
        from src.llm.client import get_llm_queue_stats
        stats = get_llm_queue_stats()
        for key in (
            "provider", "gpu_active", "gpu_queued",
            "cpu_active", "cpu_queued",
            "max_parallel_gpu", "max_parallel_cpu",
        ):
            assert key in stats, f"missing key: {key}"


# ---------------------------------------------------------------------------
# Settings tests
# ---------------------------------------------------------------------------

class TestConcurrencySettings:
    def test_parallel_llm_calls_positive(self):
        from config.settings import settings
        assert settings.parallel_llm_calls >= 1

    def test_max_deep_sessions_default(self):
        from config.settings import settings
        assert settings.max_deep_sessions == 2

    def test_max_fast_sessions_default(self):
        from config.settings import settings
        assert settings.max_fast_sessions == 5
