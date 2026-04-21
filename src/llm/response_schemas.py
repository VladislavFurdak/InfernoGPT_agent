"""Data models and schemas for LLM responses.

Contains all Pydantic models, enums, and validators used across the codebase.
Separated from parsing logic to reduce import weight — most files only need types.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


def _normalize_confidence_value(v: Any) -> float:
    """Normalize confidence: 100 → 1.0, 95 → 0.95, etc."""
    if isinstance(v, (int, float)):
        if v > 1.0:
            return min(float(v) / 100.0, 1.0)
        return max(0.0, min(float(v), 1.0))
    return 0.0


class Phase(str, Enum):
    INTAKE = "INTAKE"
    PLAN = "PLAN"
    EVIDENCE_GATHERING = "EVIDENCE_GATHERING"
    ANALYSIS = "ANALYSIS"
    VERIFY = "VERIFY"
    SYNTHESIZE = "SYNTHESIZE"
    CRITIC = "CRITIC"
    VALIDATE = "VALIDATE"
    FINALIZE = "FINALIZE"
    TIMEOUT_FINALIZE = "TIMEOUT_FINALIZE"


class ClaimType(str, Enum):
    OBSERVED = "OBSERVED"
    INFERRED = "INFERRED"
    ESTIMATED = "ESTIMATED"
    UNKNOWN = "UNKNOWN"


class ToolRequest(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMStepResponse(BaseModel):
    """Contract for every LLM step response."""

    phase: Phase
    goal: str = ""
    reasoning_summary: str = ""
    tool_request: ToolRequest | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    done: bool = False
    transition_to: Phase | None = None
    hypotheses: list[str] = Field(default_factory=list)

    @field_validator("confidence", mode="before")
    @classmethod
    def normalize_conf(cls, v: Any) -> float:
        return _normalize_confidence_value(v)

    @field_validator("hypotheses")
    @classmethod
    def limit_hypotheses(cls, v: list[str]) -> list[str]:
        return v[:5]


class FinalClaim(BaseModel):
    statement: str
    evidence_ids: list[str] = Field(default_factory=list)
    claim_type: ClaimType = ClaimType.UNKNOWN
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("confidence", mode="before")
    @classmethod
    def normalize_conf(cls, v: Any) -> float:
        return _normalize_confidence_value(v)


class FinalAnswer(BaseModel):
    answer_text: str = ""
    claims: list[FinalClaim] = Field(default_factory=list)
    overall_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    caveats: list[str] = Field(default_factory=list)

    @field_validator("overall_confidence", mode="before")
    @classmethod
    def normalize_conf(cls, v: Any) -> float:
        return _normalize_confidence_value(v)


class CriticScores(BaseModel):
    """Per-criterion scores (0-5 scale)."""
    coverage: int = 0
    calculations: int = 0
    depth: int = 0
    examples: int = 0
    sources: int = 0


class CriticResult(BaseModel):
    """Strict critic review result.

    Verdict values:
    - "pass": all scores >= 3, no major issues
    - "weak_pass": mostly good, 1-2 minor issues
    - "revise": any score <= 2 or major issue → needs targeted fixes
    - "fail": multiple scores <= 1 or critical gaps
    """
    requirements: list[str] = Field(default_factory=list)
    scores: CriticScores = Field(default_factory=CriticScores)
    major_issues: list[str] = Field(default_factory=list)
    missing_elements: list[str] = Field(default_factory=list)
    verdict: str = "fail"  # pass | weak_pass | revise | fail
    overall_score_100: int = 0
    fixes: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Backward compat: passed = verdict in (pass, weak_pass)."""
        return self.verdict in ("pass", "weak_pass")

    @property
    def score(self) -> float:
        """Backward compat: 0.0-1.0 from overall_score_100."""
        return self.overall_score_100 / 100.0

    @property
    def search_queries(self) -> list[str]:
        """Extract actionable search queries from fixes."""
        # Fixes that start with "Add" or "Search" are actionable
        return self.fixes[:6]

    @property
    def issues_summary(self) -> str:
        """One-line summary of major issues."""
        if self.major_issues:
            return "; ".join(self.major_issues[:3])
        return ""


# Legacy compat alias
CriticIssue = CriticResult  # unused after refactor but some tests may reference


class EnhancementAction(BaseModel):
    """A tool call prescribed by the completeness validator."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""


class ValidatorResult(BaseModel):
    """Result from the research completeness validator."""

    research_complete: bool = False
    completeness_score: float = Field(default=0.0, ge=0.0, le=1.0)
    missing_aspects: list[str] = Field(default_factory=list)
    enhancement_actions: list[EnhancementAction] = Field(default_factory=list)
    summary: str = ""

    @field_validator("completeness_score", mode="before")
    @classmethod
    def normalize_score(cls, v: Any) -> float:
        return _normalize_confidence_value(v)
