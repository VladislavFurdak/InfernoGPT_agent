"""Tests for evidence gating in the finalizer."""

import pytest

from src.finalizer.common import enforce_evidence_gating
from src.llm.response_parser import ClaimType, FinalAnswer, FinalClaim


class TestEvidenceGating:
    def test_observed_without_evidence_downgraded(self):
        answer = FinalAnswer(
            answer_text="Test",
            claims=[
                FinalClaim(
                    statement="Claim with no evidence",
                    evidence_ids=[],
                    claim_type=ClaimType.OBSERVED,
                    confidence=0.9,
                )
            ],
        )
        result = enforce_evidence_gating(answer, set())
        assert result.claims[0].claim_type == ClaimType.UNKNOWN
        assert result.claims[0].confidence <= 0.3

    def test_phantom_evidence_removed(self):
        answer = FinalAnswer(
            answer_text="Test",
            claims=[
                FinalClaim(
                    statement="Claim with phantom ID",
                    evidence_ids=["ev_real", "ev_phantom"],
                    claim_type=ClaimType.OBSERVED,
                    confidence=0.8,
                )
            ],
        )
        result = enforce_evidence_gating(answer, {"ev_real"})
        assert result.claims[0].evidence_ids == ["ev_real"]
        assert result.claims[0].claim_type == ClaimType.OBSERVED  # Still valid

    def test_observed_with_valid_evidence_kept(self):
        answer = FinalAnswer(
            answer_text="Test",
            claims=[
                FinalClaim(
                    statement="Valid claim",
                    evidence_ids=["ev_abc"],
                    claim_type=ClaimType.OBSERVED,
                    confidence=0.95,
                )
            ],
        )
        result = enforce_evidence_gating(answer, {"ev_abc"})
        assert result.claims[0].claim_type == ClaimType.OBSERVED
        assert result.claims[0].confidence == 0.95

    def test_inferred_without_evidence_kept(self):
        """INFERRED claims don't require evidence IDs."""
        answer = FinalAnswer(
            answer_text="Test",
            claims=[
                FinalClaim(
                    statement="Inferred claim",
                    evidence_ids=[],
                    claim_type=ClaimType.INFERRED,
                    confidence=0.6,
                )
            ],
        )
        result = enforce_evidence_gating(answer, set())
        assert result.claims[0].claim_type == ClaimType.INFERRED  # Not downgraded
