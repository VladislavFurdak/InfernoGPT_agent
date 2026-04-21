"""Tests for state machine transitions and guards."""

import pytest

from src.llm.response_parser import Phase
from src.orchestrator.state_machine import (
    is_terminal,
    is_valid_transition,
    validate_transition,
)


class TestValidTransitions:
    def test_intake_to_plan(self):
        assert is_valid_transition(Phase.INTAKE, Phase.PLAN)

    def test_intake_to_evidence(self):
        assert is_valid_transition(Phase.INTAKE, Phase.EVIDENCE_GATHERING)

    def test_plan_to_evidence(self):
        assert is_valid_transition(Phase.PLAN, Phase.EVIDENCE_GATHERING)

    def test_evidence_to_analysis(self):
        assert is_valid_transition(Phase.EVIDENCE_GATHERING, Phase.ANALYSIS)

    def test_analysis_to_verify(self):
        assert is_valid_transition(Phase.ANALYSIS, Phase.VERIFY)

    def test_verify_to_evidence(self):
        assert is_valid_transition(Phase.VERIFY, Phase.EVIDENCE_GATHERING)

    def test_verify_to_synthesize(self):
        assert is_valid_transition(Phase.VERIFY, Phase.SYNTHESIZE)

    def test_synthesize_to_critic(self):
        assert is_valid_transition(Phase.SYNTHESIZE, Phase.CRITIC)

    def test_critic_to_finalize(self):
        assert is_valid_transition(Phase.CRITIC, Phase.FINALIZE)

    def test_critic_to_evidence(self):
        assert is_valid_transition(Phase.CRITIC, Phase.EVIDENCE_GATHERING)

    def test_timeout_always_valid(self):
        for phase in Phase:
            assert is_valid_transition(phase, Phase.TIMEOUT_FINALIZE)


class TestInvalidTransitions:
    def test_intake_to_finalize(self):
        assert not is_valid_transition(Phase.INTAKE, Phase.FINALIZE)

    def test_plan_to_analysis(self):
        assert not is_valid_transition(Phase.PLAN, Phase.ANALYSIS)

    def test_evidence_to_finalize(self):
        assert not is_valid_transition(Phase.EVIDENCE_GATHERING, Phase.FINALIZE)

    def test_analysis_to_critic(self):
        assert not is_valid_transition(Phase.ANALYSIS, Phase.CRITIC)

    def test_finalize_to_anything(self):
        for phase in Phase:
            if phase != Phase.TIMEOUT_FINALIZE:
                assert not is_valid_transition(Phase.FINALIZE, phase)


class TestGuards:
    def test_analysis_requires_evidence(self):
        result = validate_transition(
            Phase.EVIDENCE_GATHERING, Phase.ANALYSIS,
            has_evidence=False,
        )
        assert result == Phase.EVIDENCE_GATHERING  # Blocked

    def test_analysis_with_evidence(self):
        result = validate_transition(
            Phase.EVIDENCE_GATHERING, Phase.ANALYSIS,
            has_evidence=True,
        )
        assert result == Phase.ANALYSIS

    def test_verify_requires_candidate(self):
        result = validate_transition(
            Phase.ANALYSIS, Phase.VERIFY,
            has_candidate_answer=False,
        )
        assert result == Phase.ANALYSIS  # Blocked

    def test_invalid_transition_stays(self):
        result = validate_transition(
            Phase.INTAKE, Phase.FINALIZE,
        )
        assert result == Phase.INTAKE  # Stays

    def test_no_transition_requested(self):
        result = validate_transition(Phase.PLAN, None)
        assert result == Phase.PLAN


class TestTerminal:
    def test_finalize_is_terminal(self):
        assert is_terminal(Phase.FINALIZE)

    def test_timeout_finalize_is_terminal(self):
        assert is_terminal(Phase.TIMEOUT_FINALIZE)

    def test_evidence_not_terminal(self):
        assert not is_terminal(Phase.EVIDENCE_GATHERING)
