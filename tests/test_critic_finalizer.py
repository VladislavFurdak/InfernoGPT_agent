"""Unit tests for src/critic/ and src/finalizer/ — Validation & Synthesis layer.

Tests the data contracts and programmatic logic (no LLM calls).
"""

from __future__ import annotations

import json

import pytest

from src.llm.response_parser import (
    ClaimType,
    CriticResult,
    FinalAnswer,
    FinalClaim,
    parse_critic_result,
    parse_final_answer,
)


# ---------------------------------------------------------------------------
# CriticResult contracts (strict format: verdict + scores)
# ---------------------------------------------------------------------------

class TestCriticResult:
    def test_passed_result(self):
        cr = CriticResult(verdict="pass", overall_score_100=85)
        assert cr.passed
        assert cr.verdict == "pass"

    def test_failed_with_issues(self):
        cr = CriticResult(
            verdict="fail",
            overall_score_100=28,
            major_issues=["No formula provided", "No sources cited"],
            fixes=["Add formula", "Add sources"],
        )
        assert not cr.passed
        assert len(cr.major_issues) == 2
        assert cr.scores.coverage == 0  # default

    def test_parse_critic_pass(self):
        raw = json.dumps({
            "requirements": ["explain X"],
            "scores": {"coverage": 4, "calculations": 5, "depth": 4, "examples": 4, "sources": 3},
            "major_issues": [], "missing_elements": [],
            "verdict": "pass", "overall_score_100": 82, "fixes": [],
        })
        result = parse_critic_result(raw)
        assert result.passed
        assert result.overall_score_100 == 82

    def test_parse_critic_fail(self):
        raw = json.dumps({
            "requirements": ["explain X", "formula"],
            "scores": {"coverage": 2, "calculations": 1, "depth": 2, "examples": 1, "sources": 0},
            "major_issues": ["No formula"], "missing_elements": ["Formula"],
            "verdict": "fail", "overall_score_100": 28, "fixes": ["Add formula"],
        })
        result = parse_critic_result(raw)
        assert not result.passed
        assert len(result.major_issues) == 1

    def test_parse_critic_garbage_returns_failed(self):
        result = parse_critic_result("totally not json")
        assert not result.passed


# ---------------------------------------------------------------------------
# FinalAnswer contracts
# ---------------------------------------------------------------------------

class TestFinalAnswer:
    def test_empty_answer(self):
        fa = FinalAnswer()
        assert fa.answer_text == ""
        assert fa.overall_confidence == 0.0

    def test_answer_with_claims(self):
        fa = FinalAnswer(
            answer_text="The answer",
            claims=[
                FinalClaim(
                    statement="Fact A",
                    evidence_ids=["e1"],
                    claim_type=ClaimType.OBSERVED,
                    confidence=0.9,
                ),
            ],
            overall_confidence=0.9,
        )
        assert len(fa.claims) == 1
        assert fa.claims[0].claim_type == ClaimType.OBSERVED

    def test_parse_final_answer_valid(self):
        raw = json.dumps({
            "answer_text": "The answer is 42.",
            "claims": [
                {
                    "statement": "Answer is 42",
                    "evidence_ids": ["ev1"],
                    "claim_type": "OBSERVED",
                    "confidence": 0.9,
                }
            ],
            "overall_confidence": 0.9,
            "caveats": ["Limited data"],
        })
        fa = parse_final_answer(raw)
        assert fa.answer_text == "The answer is 42."
        assert len(fa.claims) == 1
        assert fa.caveats == ["Limited data"]

    def test_parse_final_answer_garbage_returns_fallback(self):
        fa = parse_final_answer("not json at all")
        assert isinstance(fa, FinalAnswer)
        assert fa.overall_confidence == 0.0


# ---------------------------------------------------------------------------
# Evidence gating logic (programmatic, tested via finalizer internals)
# ---------------------------------------------------------------------------

class TestEvidenceGatingExtended:
    """Extend existing test_finalizer.py with more edge cases."""

    def test_multiple_claims_mixed(self):
        fa = FinalAnswer(
            answer_text="Mixed claims",
            claims=[
                FinalClaim(
                    statement="Observed with evidence",
                    evidence_ids=["e1"],
                    claim_type=ClaimType.OBSERVED,
                    confidence=0.8,
                ),
                FinalClaim(
                    statement="Observed without evidence",
                    evidence_ids=[],
                    claim_type=ClaimType.OBSERVED,
                    confidence=0.8,
                ),
                FinalClaim(
                    statement="Inferred",
                    evidence_ids=[],
                    claim_type=ClaimType.INFERRED,
                    confidence=0.6,
                ),
            ],
            overall_confidence=0.7,
        )
        # Simulate evidence gating
        from src.finalizer.common import enforce_evidence_gating
        valid_ids = {"e1"}
        gated = enforce_evidence_gating(fa, valid_ids)
        # OBSERVED without evidence should be downgraded
        assert gated.claims[1].claim_type == ClaimType.UNKNOWN
        # OBSERVED with evidence stays
        assert gated.claims[0].claim_type == ClaimType.OBSERVED
        # INFERRED stays
        assert gated.claims[2].claim_type == ClaimType.INFERRED

    def test_phantom_evidence_removed(self):
        fa = FinalAnswer(
            answer_text="test",
            claims=[
                FinalClaim(
                    statement="claim",
                    evidence_ids=["e1", "phantom"],
                    claim_type=ClaimType.OBSERVED,
                    confidence=0.8,
                ),
            ],
            overall_confidence=0.8,
        )
        from src.finalizer.common import enforce_evidence_gating
        gated = enforce_evidence_gating(fa, {"e1"})
        assert "phantom" not in gated.claims[0].evidence_ids
        assert "e1" in gated.claims[0].evidence_ids

    def test_inferred_claims_not_downgraded(self):
        """INFERRED claims without evidence stay INFERRED (only OBSERVED gets gated)."""
        fa = FinalAnswer(
            answer_text="test",
            claims=[
                FinalClaim(statement="a", confidence=0.8, claim_type=ClaimType.INFERRED),
                FinalClaim(statement="b", confidence=0.4, claim_type=ClaimType.ESTIMATED),
            ],
            overall_confidence=0.99,
        )
        from src.finalizer.common import enforce_evidence_gating
        gated = enforce_evidence_gating(fa, set())
        assert gated.claims[0].claim_type == ClaimType.INFERRED
        assert gated.claims[1].claim_type == ClaimType.ESTIMATED
