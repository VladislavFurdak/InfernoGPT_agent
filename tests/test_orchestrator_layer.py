"""Unit tests for src/orchestrator/ — Orchestrator layer."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from src.llm.response_parser import LLMStepResponse, Phase, ToolRequest
from src.orchestrator.budget import BudgetManager, DegradationTier
from src.orchestrator.recovery import RecoveryPolicy
from src.orchestrator.session import ResearchStage, Session, SubQuery


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

class TestSession:
    def test_initial_state(self):
        s = Session(run_id="r1", query="test")
        assert s.phase == Phase.INTAKE
        assert s.step_count == 0
        assert not s.has_candidate_answer
        assert not s.is_cancelled

    def test_increment_step(self):
        s = Session(run_id="r1", query="test")
        assert s.increment_step() == 1
        assert s.increment_step() == 2

    def test_cancel(self):
        s = Session(run_id="r1", query="test")
        s.cancel()
        assert s.is_cancelled

    def test_add_searched_query_dedup(self):
        s = Session(run_id="r1", query="test")
        s.add_searched_query("Hello World")
        s.add_searched_query("hello world")  # duplicate
        assert len(s.searched_queries) == 1

    def test_add_fetched_url_dedup(self):
        s = Session(run_id="r1", query="test")
        s.add_fetched_url("http://example.com")
        s.add_fetched_url("http://example.com")
        assert len(s.fetched_urls) == 1

    def test_increment_retry(self):
        s = Session(run_id="r1", query="test")
        assert s.increment_retry("critic") == 1
        assert s.increment_retry("critic") == 2
        assert s.get_retry_count("critic") == 2
        assert s.get_retry_count("other") == 0

    def test_phase_step_counts(self):
        s = Session(run_id="r1", query="test")
        assert s.increment_phase_steps(Phase.INTAKE) == 1
        assert s.increment_phase_steps(Phase.INTAKE) == 2
        assert s.get_phase_steps(Phase.PLAN) == 0


class TestResearchStages:
    def test_current_query_returns_unsearched(self):
        stage = ResearchStage(
            name="test", description="d",
            search_queries=[
                SubQuery(query="q1", searched=True),
                SubQuery(query="q2", searched=False),
            ],
        )
        assert stage.current_query.query == "q2"

    def test_current_query_none_when_all_done(self):
        stage = ResearchStage(
            name="test", description="d",
            search_queries=[SubQuery(query="q1", searched=True)],
        )
        assert stage.current_query is None

    def test_all_searched(self):
        stage = ResearchStage(
            name="test", description="d",
            search_queries=[
                SubQuery(query="q1", searched=True),
                SubQuery(query="q2", searched=True),
            ],
        )
        assert stage.all_searched

    def test_total_evidence(self):
        stage = ResearchStage(
            name="test", description="d",
            search_queries=[
                SubQuery(query="q1", evidence_count=3),
                SubQuery(query="q2", evidence_count=2),
            ],
        )
        assert stage.total_evidence == 5

    def test_advance_stage(self):
        s = Session(run_id="r1", query="test")
        s.research_stages = [
            ResearchStage(name="s1", description="d1"),
            ResearchStage(name="s2", description="d2"),
        ]
        next_stage = s.advance_stage()
        assert next_stage.name == "s2"
        assert s.current_stage_idx == 1
        assert s.research_stages[0].done

    def test_get_research_progress(self):
        s = Session(run_id="r1", query="test")
        s.research_stages = [
            ResearchStage(
                name="s1", description="d1",
                search_queries=[SubQuery(query="q1")],
            ),
        ]
        progress = s.get_research_progress()
        assert "s1" in progress
        assert "1/1" in progress


# ---------------------------------------------------------------------------
# RecoveryPolicy
# ---------------------------------------------------------------------------

class TestRecoveryPolicy:
    @pytest.mark.asyncio
    async def test_parse_failure_below_threshold(self):
        rp = RecoveryPolicy()
        session = Session(run_id="r1", query="test")
        session.phase = Phase.INTAKE
        repo = AsyncMock()
        result = await rp.on_parse_failure(session, repo)
        assert result is None  # Not yet at threshold

    @pytest.mark.asyncio
    async def test_parse_failure_at_threshold_forces_transition(self):
        rp = RecoveryPolicy()
        session = Session(run_id="r1", query="test")
        session.phase = Phase.INTAKE
        repo = AsyncMock()
        # Hit threshold (default 3)
        await rp.on_parse_failure(session, repo)
        await rp.on_parse_failure(session, repo)
        result = await rp.on_parse_failure(session, repo)
        assert result == Phase.PLAN  # INTAKE -> PLAN

    @pytest.mark.asyncio
    async def test_parse_failure_evidence_gathering_with_evidence(self):
        rp = RecoveryPolicy()
        session = Session(run_id="r1", query="test")
        session.phase = Phase.EVIDENCE_GATHERING

        repo = AsyncMock()
        summary = MagicMock()
        summary.total_count = 5
        repo.get_evidence_summary = AsyncMock(return_value=summary)

        for _ in range(3):
            result = await rp.on_parse_failure(session, repo)
        assert result == Phase.ANALYSIS

    @pytest.mark.asyncio
    async def test_parse_failure_evidence_gathering_no_evidence(self):
        rp = RecoveryPolicy()
        session = Session(run_id="r1", query="test")
        session.phase = Phase.EVIDENCE_GATHERING

        repo = AsyncMock()
        summary = MagicMock()
        summary.total_count = 0
        repo.get_evidence_summary = AsyncMock(return_value=summary)

        for _ in range(3):
            result = await rp.on_parse_failure(session, repo)
        assert result == Phase.TIMEOUT_FINALIZE

    def test_record_parse_success_resets(self):
        rp = RecoveryPolicy()
        rp.consecutive_parse_failures = 2
        rp.record_parse_success()
        assert rp.consecutive_parse_failures == 0

    @pytest.mark.asyncio
    async def test_tool_failure_below_threshold(self):
        rp = RecoveryPolicy()
        session = Session(run_id="r1", query="test")
        repo = AsyncMock()
        result = await rp.on_tool_failure(session, repo)
        assert result is None

    @pytest.mark.asyncio
    async def test_tool_failure_at_threshold_with_evidence(self):
        rp = RecoveryPolicy()
        session = Session(run_id="r1", query="test")

        repo = AsyncMock()
        summary = MagicMock()
        summary.total_count = 3
        repo.get_evidence_summary = AsyncMock(return_value=summary)

        for _ in range(3):
            result = await rp.on_tool_failure(session, repo)
        assert result == Phase.ANALYSIS

    def test_inject_tool_in_evidence_gathering(self):
        rp = RecoveryPolicy()
        session = Session(run_id="r1", query="test query")
        session.phase = Phase.EVIDENCE_GATHERING

        parsed = LLMStepResponse(
            phase=Phase.EVIDENCE_GATHERING,
            goal="searching",
            done=False,
            tool_request=None,
        )
        injected = rp.inject_tool_if_needed(parsed, session)
        assert injected is not None
        assert injected.tool_name == "web_search"

    def test_inject_tool_not_in_other_phases(self):
        rp = RecoveryPolicy()
        session = Session(run_id="r1", query="test")
        session.phase = Phase.ANALYSIS

        parsed = LLMStepResponse(
            phase=Phase.ANALYSIS, goal="analyzing", done=False,
        )
        assert rp.inject_tool_if_needed(parsed, session) is None

    def test_inject_tool_skips_when_done(self):
        rp = RecoveryPolicy()
        session = Session(run_id="r1", query="test")
        session.phase = Phase.EVIDENCE_GATHERING

        parsed = LLMStepResponse(
            phase=Phase.EVIDENCE_GATHERING, goal="done", done=True,
        )
        assert rp.inject_tool_if_needed(parsed, session) is None

    def test_deduplicate_search_substitutes(self):
        rp = RecoveryPolicy()
        session = Session(run_id="r1", query="machine learning")
        session.add_searched_query("machine learning")

        tr = ToolRequest(tool_name="web_search", arguments={"query": "machine learning"})
        rp.deduplicate_search(tr, session)
        assert tr.arguments["query"].lower() != "machine learning"

    def test_deduplicate_search_noop_for_new_query(self):
        rp = RecoveryPolicy()
        session = Session(run_id="r1", query="test")

        tr = ToolRequest(tool_name="web_search", arguments={"query": "new query"})
        rp.deduplicate_search(tr, session)
        assert tr.arguments["query"] == "new query"

    def test_deduplicate_search_noop_for_non_search(self):
        rp = RecoveryPolicy()
        session = Session(run_id="r1", query="test")

        tr = ToolRequest(tool_name="web_fetch", arguments={"url": "http://x.com"})
        rp.deduplicate_search(tr, session)
        assert tr.arguments["url"] == "http://x.com"

    def test_check_phase_limits_below(self):
        rp = RecoveryPolicy()
        session = Session(run_id="r1", query="test")
        session.phase = Phase.EVIDENCE_GATHERING
        result = rp.check_phase_limits(session)
        assert result is None  # Step 1, well below limit

    def test_check_phase_limits_evidence_exceeded(self):
        rp = RecoveryPolicy()
        session = Session(run_id="r1", query="test")
        session.phase = Phase.EVIDENCE_GATHERING
        # Simulate reaching the limit
        from config.settings import settings
        for _ in range(settings.max_evidence_steps - 1):
            session.increment_phase_steps(Phase.EVIDENCE_GATHERING)
        result = rp.check_phase_limits(session)
        assert result == Phase.ANALYSIS
