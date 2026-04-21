"""Pydantic schemas for evidence store data transfer."""

from __future__ import annotations

from pydantic import BaseModel, Field


class EvidenceCreate(BaseModel):
    """Schema for creating a new evidence item."""

    claim: str
    claim_type: str = "UNKNOWN"  # OBSERVED|INFERRED|ESTIMATED|UNKNOWN
    source_url: str | None = None
    source_title: str | None = None
    source_publisher: str | None = None
    source_date: str | None = None
    source_type: str = "web"  # web|computation|user_provided|inference
    excerpt_summary: str | None = None
    quality_tier: str | None = None  # Auto-classified if None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    support_strength: str = "moderate"  # strong|moderate|weak|contradictory
    notes: str | None = None


class EvidenceItem(BaseModel):
    """Full evidence item as stored."""

    id: str
    run_id: str
    step_number: int
    claim: str
    claim_type: str
    source_url: str | None = None
    source_title: str | None = None
    source_publisher: str | None = None
    source_date: str | None = None
    source_type: str
    excerpt_summary: str | None = None
    quality_tier: str
    confidence: float
    support_strength: str
    notes: str | None = None
    used_in_final: bool = False
    created_at: str


class EvidenceSummary(BaseModel):
    """Compact summary of evidence for context window."""

    total_count: int = 0
    tier_1_count: int = 0
    tier_2_count: int = 0
    tier_3_count: int = 0
    top_claims: list[str] = Field(default_factory=list)
    avg_confidence: float = 0.0


class ResearchRunCreate(BaseModel):
    query: str
    deadline_minutes: int = 60


class ResearchRunStatus(BaseModel):
    id: str
    query: str
    status: str
    current_phase: str
    step_count: int
    started_at: str
    deadline_at: str
    finished_at: str | None = None
    final_answer: str | None = None


class StepLogItem(BaseModel):
    id: str
    run_id: str
    step_number: int
    phase: str
    tool_name: str | None = None
    reasoning_summary: str | None = None
    elapsed_ms: int | None = None
    error: str | None = None
    created_at: str
