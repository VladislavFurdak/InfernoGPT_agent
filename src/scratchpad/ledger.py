"""Working memory: research ledger with step summaries and active hypotheses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Awaitable, Callable

from config.settings import settings
from src.logging_.logger import get_logger

logger = get_logger(__name__)

# Callback type for LLM-based compression: (summaries_text) -> compressed_text | None
CompressCallback = Callable[[str], Awaitable[str | None]]


@dataclass
class Ledger:
    """Per-run working memory. Manages step summaries and hypotheses."""

    run_id: str
    step_summaries: list[str] = field(default_factory=list)
    hypotheses: list[str] = field(default_factory=list)
    _steps_since_compress: int = 0
    _compress_fn: CompressCallback | None = None

    def set_compress_callback(self, fn: CompressCallback) -> None:
        """Inject the LLM-based compression function."""
        self._compress_fn = fn

    def append_step_summary(self, summary: str) -> None:
        """Add a step summary and track compression schedule."""
        self.step_summaries.append(summary)
        self._steps_since_compress += 1

    def get_recent_summaries(self, last_n: int = 3) -> list[str]:
        """Get the most recent N summaries."""
        return self.step_summaries[-last_n:]

    def set_hypotheses(self, hypotheses: list[str]) -> None:
        """Set active hypotheses (max 5)."""
        self.hypotheses = hypotheses[: settings.max_active_hypotheses]

    def should_compress(self) -> bool:
        """Check if it's time to compress old summaries."""
        return self._steps_since_compress >= settings.summarize_every_n_steps

    def compress(self, compressed_summary: str) -> None:
        """Replace all but the last 2 summaries with a compressed version."""
        if len(self.step_summaries) <= 2:
            return
        keep = self.step_summaries[-2:]
        self.step_summaries = [compressed_summary] + keep
        self._steps_since_compress = 0

    async def compress_if_needed(self) -> bool:
        """Check schedule and run LLM compression if due. Returns True if compressed."""
        if not self.should_compress():
            return False
        if not self._compress_fn:
            logger.warning("ledger_compress_no_callback")
            return False

        summaries = self.step_summaries[:-2]
        if not summaries:
            return False

        try:
            result = await self._compress_fn("\n".join(summaries))
            if result:
                self.compress(result)
                return True
        except Exception as e:
            logger.error("ledger_compress_failed", error=str(e))
        return False

    def get_evidence_context(self, evidence_summary_text: str) -> str:
        """Build a compact text representation for the LLM context window."""
        parts = []
        if self.hypotheses:
            parts.append("Hypotheses: " + "; ".join(self.hypotheses))
        recent = self.get_recent_summaries()
        if recent:
            parts.append("Recent: " + " | ".join(recent))
        if evidence_summary_text:
            parts.append(evidence_summary_text)
        return "\n".join(parts)
