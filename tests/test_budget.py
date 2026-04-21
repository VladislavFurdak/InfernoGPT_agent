"""Tests for time budget management."""

import time
import pytest

from src.orchestrator.budget import BudgetManager, DegradationTier


class TestBudgetManager:
    def test_initial_status(self):
        budget = BudgetManager.from_minutes(60)
        status = budget.check()
        assert status.fraction_remaining > 0.99
        assert status.tier == DegradationTier.WIDE_SEARCH
        assert not status.should_finalize

    def test_expired(self):
        # Create budget that already expired
        budget = BudgetManager(time.monotonic() - 1)
        assert budget.is_expired()
        status = budget.check()
        assert status.should_finalize

    def test_tool_timeout_normal(self):
        budget = BudgetManager.from_minutes(60)
        timeout = budget.tool_timeout("web_search")
        assert timeout > 0

    def test_summary_format(self):
        budget = BudgetManager.from_minutes(60)
        status = budget.check()
        summary = status.summary()
        assert "Time:" in summary
        assert "Tier:" in summary
