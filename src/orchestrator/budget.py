"""Time-budget tracker and degradation policy."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum

from config.settings import settings


class DegradationTier(str, Enum):
    WIDE_SEARCH = "wide_search"           # 100-50% time remaining
    GAP_CLOSING = "gap_closing"           # 50-20%
    STRONGEST_ONLY = "strongest_only"     # 20-5%
    FINALIZE_NOW = "finalize_now"         # <5%


@dataclass
class BudgetStatus:
    """Current budget state."""

    elapsed_seconds: float
    remaining_seconds: float
    fraction_remaining: float
    tier: DegradationTier
    should_finalize: bool

    @property
    def elapsed_minutes(self) -> float:
        return round(self.elapsed_seconds / 60, 1)

    @property
    def remaining_minutes(self) -> float:
        return round(self.remaining_seconds / 60, 1)

    def summary(self) -> str:
        return (
            f"Time: {self.elapsed_minutes}m elapsed, {self.remaining_minutes}m remaining "
            f"({self.fraction_remaining:.0%}). Tier: {self.tier.value}"
        )


class BudgetManager:
    """Manages wall-clock time budget for a research run."""

    def __init__(self, deadline_timestamp: float) -> None:
        self.start_time = time.monotonic()
        self.deadline = deadline_timestamp
        self._total_budget = deadline_timestamp - self.start_time

    @classmethod
    def from_minutes(cls, minutes: int | None = None) -> BudgetManager:
        """Create a budget manager with a deadline N minutes from now."""
        minutes = minutes or settings.default_deadline_minutes
        deadline = time.monotonic() + (minutes * 60)
        return cls(deadline)

    def check(self) -> BudgetStatus:
        """Check the current budget status."""
        now = time.monotonic()
        elapsed = now - self.start_time
        remaining = max(0, self.deadline - now)
        fraction = remaining / self._total_budget if self._total_budget > 0 else 0

        if fraction <= settings.degradation_strongest_only:
            tier = DegradationTier.FINALIZE_NOW
        elif fraction <= settings.degradation_gap_closing:
            tier = DegradationTier.STRONGEST_ONLY
        elif fraction <= settings.degradation_wide_search:
            tier = DegradationTier.GAP_CLOSING
        else:
            tier = DegradationTier.WIDE_SEARCH

        return BudgetStatus(
            elapsed_seconds=elapsed,
            remaining_seconds=remaining,
            fraction_remaining=fraction,
            tier=tier,
            should_finalize=(tier == DegradationTier.FINALIZE_NOW),
        )

    def is_expired(self) -> bool:
        return time.monotonic() >= self.deadline

    def tool_timeout(self, tool_name: str) -> int:
        """Get the timeout for a specific tool, possibly reduced near deadline."""
        base_timeouts = {
            "web_search": settings.step_timeout_web_fetch,
            "web_fetch": settings.step_timeout_web_fetch,
            "python_exec": settings.step_timeout_python_exec,
        }
        base = base_timeouts.get(tool_name, 30)

        # Reduce timeouts when time is tight
        status = self.check()
        if status.tier == DegradationTier.STRONGEST_ONLY:
            return min(base, 15)
        if status.tier == DegradationTier.FINALIZE_NOW:
            return min(base, 10)
        return base
