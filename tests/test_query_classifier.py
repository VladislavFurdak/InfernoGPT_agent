"""Unit tests for src/orchestrator/query_classifier.py — complexity routing."""

from __future__ import annotations

import pytest

from src.orchestrator.query_classifier import (
    ALLOWED_PHASES,
    QueryComplexity,
    classify_query,
    get_allowed_phases,
    reroute_phase,
)
from src.orchestrator.state_machine import Phase


# ---------------------------------------------------------------------------
# Classification tests
# ---------------------------------------------------------------------------

class TestClassifyQuery:
    # --- SIMPLE queries ---
    def test_simple_what_is(self):
        assert classify_query("What is the capital of France") == QueryComplexity.SIMPLE

    def test_simple_who_is(self):
        assert classify_query("Who is the CEO of Apple") == QueryComplexity.SIMPLE

    def test_simple_when(self):
        assert classify_query("When was Python created") == QueryComplexity.SIMPLE

    def test_simple_how_much(self):
        assert classify_query("How much does iPhone 15 cost") == QueryComplexity.SIMPLE

    def test_simple_short_factual(self):
        assert classify_query("Population of Tokyo") == QueryComplexity.SIMPLE

    def test_simple_ukrainian(self):
        assert classify_query("Що таке Python") == QueryComplexity.SIMPLE

    def test_simple_russian(self):
        assert classify_query("Кто изобрёл интернет") == QueryComplexity.SIMPLE

    # --- COMPLEX queries ---
    def test_complex_comparison(self):
        assert classify_query(
            "Compare React and Vue for enterprise applications, "
            "considering performance, ecosystem, and learning curve"
        ) == QueryComplexity.COMPLEX

    def test_complex_analysis(self):
        assert classify_query(
            "Analyze the impact of artificial intelligence on job markets "
            "across different sectors in the United States"
        ) == QueryComplexity.COMPLEX

    def test_complex_multiple_questions(self):
        assert classify_query(
            "What are the pros and cons of microservices? "
            "How do they compare to monolithic architecture?"
        ) == QueryComplexity.COMPLEX

    def test_complex_research(self):
        assert classify_query(
            "Research the comprehensive effects of remote work on productivity, "
            "mental health, and company culture in tech companies"
        ) == QueryComplexity.COMPLEX

    def test_complex_ukrainian(self):
        assert classify_query(
            "Проаналізуй переваги та недоліки різних фреймворків "
            "для веб-розробки в контексті великих проектів"
        ) == QueryComplexity.COMPLEX

    def test_complex_pros_cons(self):
        assert classify_query(
            "What are the advantages and disadvantages of nuclear energy "
            "compared to solar and wind power"
        ) == QueryComplexity.COMPLEX

    # --- MODERATE queries ---
    def test_moderate_how_does(self):
        assert classify_query(
            "How does garbage collection work in Java and what algorithms does it use"
        ) == QueryComplexity.MODERATE

    def test_moderate_explain(self):
        assert classify_query(
            "Explain the architecture of transformer neural networks"
        ) == QueryComplexity.MODERATE

    def test_moderate_medium_length(self):
        assert classify_query(
            "Best practices for securing REST APIs in production environments"
        ) == QueryComplexity.MODERATE

    # --- Edge cases ---
    def test_empty_query(self):
        assert classify_query("") == QueryComplexity.SIMPLE

    def test_whitespace_only(self):
        assert classify_query("   ") == QueryComplexity.SIMPLE


# ---------------------------------------------------------------------------
# Allowed phases tests
# ---------------------------------------------------------------------------

class TestAllowedPhases:
    def test_simple_excludes_plan(self):
        phases = get_allowed_phases(QueryComplexity.SIMPLE)
        assert Phase.PLAN not in phases

    def test_simple_excludes_critic(self):
        phases = get_allowed_phases(QueryComplexity.SIMPLE)
        assert Phase.CRITIC not in phases

    def test_simple_excludes_analysis(self):
        phases = get_allowed_phases(QueryComplexity.SIMPLE)
        assert Phase.ANALYSIS not in phases

    def test_simple_excludes_verify(self):
        phases = get_allowed_phases(QueryComplexity.SIMPLE)
        assert Phase.VERIFY not in phases

    def test_simple_includes_evidence(self):
        phases = get_allowed_phases(QueryComplexity.SIMPLE)
        assert Phase.EVIDENCE_GATHERING in phases

    def test_simple_includes_finalize(self):
        phases = get_allowed_phases(QueryComplexity.SIMPLE)
        assert Phase.FINALIZE in phases

    def test_simple_includes_synthesize(self):
        phases = get_allowed_phases(QueryComplexity.SIMPLE)
        assert Phase.SYNTHESIZE in phases

    def test_moderate_excludes_plan(self):
        phases = get_allowed_phases(QueryComplexity.MODERATE)
        assert Phase.PLAN not in phases

    def test_moderate_excludes_critic(self):
        phases = get_allowed_phases(QueryComplexity.MODERATE)
        assert Phase.CRITIC not in phases

    def test_moderate_includes_analysis(self):
        phases = get_allowed_phases(QueryComplexity.MODERATE)
        assert Phase.ANALYSIS in phases

    def test_complex_includes_all_phases(self):
        phases = get_allowed_phases(QueryComplexity.COMPLEX)
        for phase in Phase:
            assert phase in phases

    def test_timeout_finalize_always_allowed(self):
        for complexity in QueryComplexity:
            assert Phase.TIMEOUT_FINALIZE in get_allowed_phases(complexity)


# ---------------------------------------------------------------------------
# Reroute tests
# ---------------------------------------------------------------------------

class TestReroutePhase:
    def test_allowed_phase_passes_through(self):
        result = reroute_phase(Phase.EVIDENCE_GATHERING, QueryComplexity.SIMPLE, Phase.INTAKE)
        assert result == Phase.EVIDENCE_GATHERING

    def test_simple_plan_rerouted_to_evidence(self):
        result = reroute_phase(Phase.PLAN, QueryComplexity.SIMPLE, Phase.INTAKE)
        assert result == Phase.EVIDENCE_GATHERING

    def test_simple_analysis_rerouted_to_synthesize(self):
        result = reroute_phase(Phase.ANALYSIS, QueryComplexity.SIMPLE, Phase.EVIDENCE_GATHERING)
        assert result == Phase.SYNTHESIZE

    def test_simple_critic_rerouted_to_finalize(self):
        result = reroute_phase(Phase.CRITIC, QueryComplexity.SIMPLE, Phase.SYNTHESIZE)
        assert result == Phase.FINALIZE

    def test_simple_verify_rerouted_to_synthesize(self):
        result = reroute_phase(Phase.VERIFY, QueryComplexity.SIMPLE, Phase.EVIDENCE_GATHERING)
        assert result == Phase.SYNTHESIZE

    def test_moderate_plan_rerouted_to_evidence(self):
        result = reroute_phase(Phase.PLAN, QueryComplexity.MODERATE, Phase.INTAKE)
        assert result == Phase.EVIDENCE_GATHERING

    def test_moderate_critic_rerouted_to_finalize(self):
        result = reroute_phase(Phase.CRITIC, QueryComplexity.MODERATE, Phase.SYNTHESIZE)
        assert result == Phase.FINALIZE

    def test_moderate_analysis_allowed(self):
        result = reroute_phase(Phase.ANALYSIS, QueryComplexity.MODERATE, Phase.EVIDENCE_GATHERING)
        assert result == Phase.ANALYSIS

    def test_complex_no_rerouting(self):
        for phase in Phase:
            result = reroute_phase(phase, QueryComplexity.COMPLEX, Phase.INTAKE)
            assert result == phase

    def test_finalize_always_allowed(self):
        for complexity in QueryComplexity:
            result = reroute_phase(Phase.FINALIZE, complexity, Phase.SYNTHESIZE)
            assert result == Phase.FINALIZE

    def test_timeout_finalize_always_allowed(self):
        for complexity in QueryComplexity:
            result = reroute_phase(Phase.TIMEOUT_FINALIZE, complexity, Phase.EVIDENCE_GATHERING)
            assert result == Phase.TIMEOUT_FINALIZE
