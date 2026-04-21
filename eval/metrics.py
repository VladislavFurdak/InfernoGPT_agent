"""Evaluation metrics for research agent quality."""

from __future__ import annotations

from dataclasses import dataclass

from src.llm.response_parser import FinalAnswer


@dataclass
class EvalResult:
    task_id: str
    correct: bool
    evidence_coverage: float  # Fraction of OBSERVED claims with evidence
    hallucination_count: int  # OBSERVED claims without evidence
    total_claims: int
    steps_used: int
    time_seconds: float
    confidence: float


def score_answer(
    answer: FinalAnswer,
    expected_contains: list[str],
    steps_used: int = 0,
    time_seconds: float = 0.0,
    task_id: str = "",
) -> EvalResult:
    """Score a final answer against expected values."""
    # Correctness: does the answer contain any expected substring?
    text = answer.answer_text.lower()
    correct = any(exp.lower() in text for exp in expected_contains)

    # Evidence coverage
    observed_claims = [c for c in answer.claims if c.claim_type == "OBSERVED"]
    if observed_claims:
        with_evidence = sum(1 for c in observed_claims if c.evidence_ids)
        coverage = with_evidence / len(observed_claims)
        hallucinations = len(observed_claims) - with_evidence
    else:
        coverage = 1.0  # No OBSERVED claims = no violations
        hallucinations = 0

    return EvalResult(
        task_id=task_id,
        correct=correct,
        evidence_coverage=round(coverage, 2),
        hallucination_count=hallucinations,
        total_claims=len(answer.claims),
        steps_used=steps_used,
        time_seconds=time_seconds,
        confidence=answer.overall_confidence,
    )
