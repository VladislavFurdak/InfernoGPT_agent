"""SQLAlchemy ORM models for the evidence store."""

from __future__ import annotations

from sqlalchemy import Column, Float, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class ResearchRun(Base):
    __tablename__ = "research_runs"

    id = Column(String, primary_key=True)
    query = Column(Text, nullable=False)
    status = Column(String, nullable=False, default="running")  # running|completed|failed|timeout
    current_phase = Column(String, nullable=False, default="INTAKE")
    step_count = Column(Integer, nullable=False, default=0)
    started_at = Column(String, nullable=False)
    deadline_at = Column(String, nullable=False)
    finished_at = Column(String, nullable=True)
    final_answer = Column(Text, nullable=True)  # JSON: FinalAnswer
    config_snapshot = Column(Text, nullable=True)  # JSON
    created_at = Column(String, nullable=False)


class Evidence(Base):
    __tablename__ = "evidence"

    id = Column(String, primary_key=True)
    run_id = Column(String, nullable=False, index=True)
    step_number = Column(Integer, nullable=False)
    claim = Column(Text, nullable=False)
    claim_type = Column(String, nullable=False)  # OBSERVED|INFERRED|ESTIMATED|UNKNOWN
    source_url = Column(Text, nullable=True)
    source_title = Column(Text, nullable=True)
    source_publisher = Column(Text, nullable=True)
    source_date = Column(String, nullable=True)
    source_type = Column(String, nullable=False)  # web|computation|user_provided|inference
    excerpt_summary = Column(Text, nullable=True)
    quality_tier = Column(String, nullable=False)  # tier_1|tier_2|tier_3
    confidence = Column(Float, nullable=False)
    support_strength = Column(String, nullable=False)  # strong|moderate|weak|contradictory
    notes = Column(Text, nullable=True)
    used_in_final = Column(Integer, nullable=False, default=0)
    created_at = Column(String, nullable=False)

    __table_args__ = (
        Index("idx_evidence_quality", "run_id", "quality_tier"),
    )


class StepLog(Base):
    __tablename__ = "step_log"

    id = Column(String, primary_key=True)
    run_id = Column(String, nullable=False)
    step_number = Column(Integer, nullable=False)
    phase = Column(String, nullable=False)
    llm_request = Column(Text, nullable=True)  # JSON
    llm_response = Column(Text, nullable=True)  # JSON
    parsed_response = Column(Text, nullable=True)  # JSON
    tool_name = Column(String, nullable=True)
    tool_args = Column(Text, nullable=True)  # JSON
    tool_result = Column(Text, nullable=True)  # JSON
    reasoning_summary = Column(Text, nullable=True)
    elapsed_ms = Column(Integer, nullable=True)
    error = Column(Text, nullable=True)
    created_at = Column(String, nullable=False)

    __table_args__ = (
        Index("idx_step_log_run", "run_id", "step_number"),
    )
