"""Test fixtures: in-memory DB, mock LLM, mock tools."""

from __future__ import annotations

import json
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.evidence_store.models import Base
from src.evidence_store.repository import EvidenceRepository
from src.llm.response_parser import Phase


@pytest_asyncio.fixture
async def db_session():
    """In-memory SQLite async session for tests."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session

    await engine.dispose()


@pytest_asyncio.fixture
async def repo(db_session):
    """Evidence repository backed by in-memory DB."""
    return EvidenceRepository(db_session)


@pytest.fixture
def sample_step_response():
    """A valid LLM step response as raw JSON string."""
    return json.dumps({
        "phase": "EVIDENCE_GATHERING",
        "goal": "Search for primary sources",
        "reasoning_summary": "Need to find official documentation",
        "tool_request": {
            "tool_name": "web_search",
            "arguments": {"query": "test query"}
        },
        "confidence": 0.3,
        "done": False,
        "transition_to": None,
        "hypotheses": ["Hypothesis A", "Hypothesis B"]
    })


@pytest.fixture
def sample_critic_response_pass():
    return json.dumps({
        "requirements": ["explain topic"],
        "scores": {"coverage": 4, "calculations": 5, "depth": 4, "examples": 4, "sources": 3},
        "major_issues": [],
        "missing_elements": [],
        "verdict": "pass",
        "overall_score_100": 82,
        "fixes": [],
    })


@pytest.fixture
def sample_critic_response_fail():
    return json.dumps({
        "requirements": ["explain topic", "provide formula"],
        "scores": {"coverage": 2, "calculations": 1, "depth": 2, "examples": 1, "sources": 0},
        "major_issues": ["No formula provided", "No sources cited"],
        "missing_elements": ["Payback formula", "Sources"],
        "verdict": "fail",
        "overall_score_100": 28,
        "fixes": ["Add formula: payback = cost / savings", "Add specific sources"],
    })


@pytest.fixture
def sample_final_answer():
    return json.dumps({
        "answer_text": "The answer is 42.",
        "claims": [
            {
                "statement": "The answer is 42",
                "evidence_ids": ["ev_abc123"],
                "claim_type": "OBSERVED",
                "confidence": 0.9
            }
        ],
        "overall_confidence": 0.9,
        "caveats": []
    })
