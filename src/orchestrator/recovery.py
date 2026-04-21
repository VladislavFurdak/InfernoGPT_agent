"""Recovery policy: handles anti-stuck logic for the orchestrator.

Consolidates parse failure tracking, tool failure tracking,
forced phase transitions, and tool injection into a single policy class.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from config.settings import settings
from src.llm.response_parser import LLMStepResponse, Phase, ToolRequest
from src.logging_.logger import get_logger
from src.tools.query_expander import expand_query


def _sanitize_search_query(query: str) -> str:
    """Fix common LLM query generation artifacts.

    Main problem: 7B model generates ``Einstein"s`` inside JSON,
    parser sees the ``"`` as end-of-string → query becomes ``'s theory of relativity``.
    Also handles: leading punctuation, smart quotes, orphaned possessives.
    """
    # Normalize smart quotes to ASCII
    query = query.replace("\u2018", "'").replace("\u2019", "'")
    query = query.replace("\u201c", '"').replace("\u201d", '"')
    # Strip leading possessive artifact: 's ... → ...
    query = re.sub(r"^['\"]s\b\s*", "", query)
    # Remove leading/trailing junk punctuation
    query = query.strip(" '\"-,;:")
    return query

if TYPE_CHECKING:
    from src.evidence_store.repository import EvidenceRepository
    from src.orchestrator.session import Session

logger = get_logger(__name__)


def _print(msg: str) -> None:
    print(f"[ResearchCore] {msg}", flush=True)


class RecoveryPolicy:
    """Tracks consecutive failures and decides when to force transitions or inject tools."""

    def __init__(self) -> None:
        self.consecutive_parse_failures: int = 0
        self.consecutive_tool_failures: int = 0
        self.consecutive_injections: int = 0     # Track how many times we injected search in a row
        self.max_consecutive_injections: int = 3  # After 3 injected searches without model action, stop
        self._recent_goals: list[str] = []       # Track goals for stale detection
        self._last_phase: Phase | None = None    # Reset goals on phase change

    def record_parse_success(self) -> None:
        self.consecutive_parse_failures = 0

    def record_tool_success(self) -> None:
        self.consecutive_tool_failures = 0

    async def on_parse_failure(
        self, session: Session, repo: EvidenceRepository,
    ) -> Phase | None:
        """Handle a parse failure. Returns a forced phase if threshold exceeded, else None."""
        self.consecutive_parse_failures += 1
        _print(
            f"    PARSE FAILED "
            f"({self.consecutive_parse_failures}/{settings.max_parse_failures})"
        )

        if self.consecutive_parse_failures < settings.max_parse_failures:
            return None

        # Threshold exceeded — force transition
        self.consecutive_parse_failures = 0
        forced = await self._force_forward(session, repo)
        _print(f"    >>> FORCED TRANSITION to {forced.value}")
        return forced

    async def on_tool_failure(
        self, session: Session, repo: EvidenceRepository,
    ) -> Phase | None:
        """Handle a tool failure. Returns a forced phase if threshold exceeded, else None."""
        self.consecutive_tool_failures += 1

        if self.consecutive_tool_failures < settings.max_tool_failures:
            return None

        self.consecutive_tool_failures = 0
        evidence_summary = await repo.get_evidence_summary(session.run_id)
        if evidence_summary.total_count > 0:
            _print("    Too many tool failures with evidence — forcing ANALYSIS")
            return Phase.ANALYSIS
        _print("    Too many tool failures without evidence — forcing TIMEOUT_FINALIZE")
        return Phase.TIMEOUT_FINALIZE

    def inject_tool_if_needed(
        self, parsed: LLMStepResponse, session: Session,
    ) -> ToolRequest | None:
        """In EVIDENCE_GATHERING, if model returned no tool and isn't done, inject web_search.

        Limits consecutive injections to prevent infinite search loops
        (e.g. model keeps returning no tool, we keep injecting variations of same query).
        """
        if session.phase != Phase.EVIDENCE_GATHERING:
            return None
        if parsed.tool_request or parsed.done:
            self.consecutive_injections = 0  # Reset when model takes action
            return None

        # Stop injecting after N consecutive times — model clearly can't find more
        if self.consecutive_injections >= self.max_consecutive_injections:
            _print(
                f"    NO TOOL — {self.consecutive_injections} consecutive injections reached, "
                f"forcing transition instead of more searches"
            )
            self.consecutive_injections = 0
            parsed.done = True
            parsed.transition_to = Phase.ANALYSIS
            return None

        self.consecutive_injections += 1

        sq = session.current_sub_query
        if sq:
            forced_query = _sanitize_search_query(sq.query)
            stage = session.current_stage
            _print(
                f"    NO TOOL — injecting search from plan "
                f"[{stage.name if stage else '?'}]: '{forced_query}'"
            )
        else:
            forced_query = _sanitize_search_query(
                self._get_next_search_query(
                    session.query, session.searched_queries
                )
            )
            _print(f"    NO TOOL — injecting search: '{forced_query}'")

        return ToolRequest(tool_name="web_search", arguments={"query": forced_query})

    def deduplicate_search(
        self, tool_request: ToolRequest, session: Session,
    ) -> None:
        """If a web_search query was already used, substitute a variation or skip.

        If no unique variation can be found, nullifies the tool request
        so the caller skips execution instead of repeating the same search.
        """
        if tool_request.tool_name != "web_search":
            return
        q = (tool_request.arguments.get("query") or "").strip().lower()
        if not q:
            return

        already = [s.lower() for s in session.searched_queries]
        if q not in already:
            return

        # Try to find a unique variation
        sq = session.current_sub_query
        if sq and _sanitize_search_query(sq.query).strip().lower() not in already:
            new_q = _sanitize_search_query(sq.query)
        else:
            new_q = self._get_next_search_query(
                session.query, session.searched_queries
            )

        # If the "new" query is still a duplicate — skip this search entirely
        if new_q.strip().lower() in already:
            _print(f"    DEDUP: '{q}' already searched, no unique variation — skipping search")
            tool_request.tool_name = "__skip__"  # runner will skip execution
            return

        _print(f"    DEDUP: '{q}' already searched, using: '{new_q}'")
        tool_request.arguments["query"] = new_q

    def check_phase_limits(self, session: Session) -> Phase | None:
        """Check if phase step limits are exceeded. Returns forced phase or None."""
        from src.orchestrator.query_classifier import QueryComplexity

        phase_steps = session.increment_phase_steps(session.phase)

        # Use complexity-aware evidence step limits
        if session.phase == Phase.EVIDENCE_GATHERING:
            if session.complexity == QueryComplexity.SIMPLE:
                max_ev = settings.simple_max_evidence_steps
            elif session.complexity == QueryComplexity.MODERATE:
                max_ev = settings.moderate_max_evidence_steps
            else:
                max_ev = settings.max_evidence_steps
        else:
            max_ev = settings.max_evidence_steps

        if (
            session.phase == Phase.EVIDENCE_GATHERING
            and phase_steps >= max_ev
        ):
            _print(
                f"  >>> MAX EVIDENCE STEPS ({max_ev}) reached "
                f"— needs transition (complexity={session.complexity.value})"
            )
            # Caller must check evidence count to decide ANALYSIS vs TIMEOUT_FINALIZE
            return Phase.ANALYSIS  # Caller overrides to TIMEOUT_FINALIZE if no evidence

        # Phase-specific limits for ANALYSIS and SYNTHESIZE
        if (
            session.phase == Phase.ANALYSIS
            and phase_steps >= settings.max_analysis_steps
        ):
            _print(
                f"  >>> MAX ANALYSIS STEPS ({settings.max_analysis_steps}) "
                f"reached — forcing CRITIC"
            )
            return Phase.CRITIC

        if (
            session.phase == Phase.SYNTHESIZE
            and phase_steps >= settings.max_synthesize_steps
        ):
            _print(
                f"  >>> MAX SYNTHESIZE STEPS ({settings.max_synthesize_steps}) "
                f"reached — forcing CRITIC"
            )
            return Phase.CRITIC

        # Generic phase limit for all other phases
        if (
            phase_steps >= settings.max_phase_steps
            and session.phase not in (Phase.FINALIZE, Phase.TIMEOUT_FINALIZE)
        ):
            _print(
                f"  >>> MAX PHASE STEPS ({settings.max_phase_steps}) "
                f"in {session.phase.value} — forcing forward"
            )
            if session.phase in (Phase.ANALYSIS, Phase.SYNTHESIZE):
                return Phase.CRITIC
            return Phase.TIMEOUT_FINALIZE

        return None

    def check_stale_goal(
        self, parsed: LLMStepResponse, session: Session,
    ) -> Phase | None:
        """Detect repeated identical goals and force phase transition.

        If the model returns the same goal N times in a row (stale_goal_threshold),
        it's stuck — force it forward.

        EVIDENCE_GATHERING is exempt: goals naturally repeat there because
        the model keeps searching for the same topic. Phase step limits
        handle that case instead.
        """
        # Skip stale detection in EVIDENCE_GATHERING — goals naturally repeat
        # (e.g. "search for more about relativity" x5 is normal behavior)
        if session.phase == Phase.EVIDENCE_GATHERING:
            return None

        # Reset on phase change
        if self._last_phase != session.phase:
            self._recent_goals.clear()
            self._last_phase = session.phase

        # Normalize and track
        goal = (parsed.goal or "").strip().lower()
        if not goal:
            return None
        self._recent_goals.append(goal)

        # Keep only recent goals
        threshold = settings.stale_goal_threshold
        if len(self._recent_goals) > threshold + 2:
            self._recent_goals = self._recent_goals[-(threshold + 2):]

        # Check if last N goals are semantically identical
        # Use first 30 chars for fuzzy comparison — catches slight rewording
        # Also check if all goals share the same first 20 chars (very common in loops)
        if len(self._recent_goals) >= threshold:
            last_n = self._recent_goals[-threshold:]
            prefixes_30 = {g[:30] for g in last_n}
            prefixes_20 = {g[:20] for g in last_n}
            if len(set(last_n)) == 1 or len(prefixes_30) == 1 or len(prefixes_20) == 1:
                self._recent_goals.clear()
                if session.phase in (Phase.ANALYSIS, Phase.SYNTHESIZE):
                    _print(
                        f"  >>> STALE GOAL detected ({threshold}x '{goal[:50]}') "
                        f"— forcing CRITIC"
                    )
                    return Phase.CRITIC
                _print(
                    f"  >>> STALE GOAL detected ({threshold}x '{goal[:50]}') "
                    f"— forcing TIMEOUT_FINALIZE"
                )
                return Phase.TIMEOUT_FINALIZE

        return None

    @staticmethod
    def _get_next_search_query(query: str, searched: list[str]) -> str:
        variations = expand_query(query, count=5, already_searched=searched)
        return variations[0] if variations else query

    @staticmethod
    async def _force_forward(
        session: Session, repo: EvidenceRepository,
    ) -> Phase:
        """Decide the best phase to jump to when stuck."""
        if session.phase == Phase.INTAKE:
            return Phase.PLAN
        if session.phase == Phase.PLAN:
            return Phase.EVIDENCE_GATHERING
        if session.phase == Phase.EVIDENCE_GATHERING:
            ev = await repo.get_evidence_summary(session.run_id)
            if ev.total_count > 0:
                return Phase.ANALYSIS
            return Phase.TIMEOUT_FINALIZE
        return Phase.TIMEOUT_FINALIZE
