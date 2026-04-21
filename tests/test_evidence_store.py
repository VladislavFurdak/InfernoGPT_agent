"""Tests for evidence store CRUD and quality classification."""

import pytest

from src.evidence_store.repository import EvidenceRepository, classify_quality_tier
from src.evidence_store.schemas import EvidenceCreate


class TestQualityClassification:
    def test_computation_is_tier1(self):
        assert classify_quality_tier(None, "computation") == "tier_1"

    def test_gov_domain(self):
        assert classify_quality_tier("https://www.nih.gov/research", "web") == "tier_1"

    def test_edu_domain(self):
        assert classify_quality_tier("https://mit.edu/papers/x", "web") == "tier_1"

    def test_arxiv(self):
        assert classify_quality_tier("https://arxiv.org/abs/1234", "web") == "tier_1"

    def test_stackoverflow(self):
        assert classify_quality_tier("https://stackoverflow.com/q/123", "web") == "tier_2"

    def test_github(self):
        assert classify_quality_tier("https://github.com/org/repo", "web") == "tier_2"

    def test_random_domain(self):
        assert classify_quality_tier("https://random-blog.xyz/post", "web") == "tier_3"

    def test_no_url(self):
        assert classify_quality_tier(None, "web") == "tier_3"


@pytest.mark.asyncio
async def test_create_and_get_run(repo):
    run_id = await repo.create_run("test query", "2099-01-01T00:00:00Z")
    assert run_id
    run = await repo.get_run(run_id)
    assert run is not None
    assert run.query == "test query"
    assert run.status == "running"


@pytest.mark.asyncio
async def test_add_and_get_evidence(repo):
    run_id = await repo.create_run("test", "2099-01-01T00:00:00Z")
    ev_id = await repo.add_evidence(
        run_id, 1,
        EvidenceCreate(
            claim="Test claim",
            claim_type="OBSERVED",
            source_type="web",
            source_url="https://arxiv.org/abs/1234",
            confidence=0.9,
        )
    )
    assert ev_id.startswith("ev_")

    items = await repo.get_evidence_for_run(run_id)
    assert len(items) == 1
    assert items[0].claim == "Test claim"
    assert items[0].quality_tier == "tier_1"  # arxiv = tier_1


@pytest.mark.asyncio
async def test_evidence_summary(repo):
    run_id = await repo.create_run("test", "2099-01-01T00:00:00Z")
    await repo.add_evidence(run_id, 1, EvidenceCreate(
        claim="Claim A", source_type="computation", confidence=0.9,
    ))
    await repo.add_evidence(run_id, 2, EvidenceCreate(
        claim="Claim B", source_type="web", source_url="https://random.com",
        confidence=0.5,
    ))

    summary = await repo.get_evidence_summary(run_id)
    assert summary.total_count == 2
    assert summary.tier_1_count == 1  # computation
    assert summary.tier_3_count == 1  # random.com
    assert summary.avg_confidence == 0.7


@pytest.mark.asyncio
async def test_mark_used_in_final(repo):
    run_id = await repo.create_run("test", "2099-01-01T00:00:00Z")
    ev_id = await repo.add_evidence(run_id, 1, EvidenceCreate(
        claim="Used claim", source_type="web", confidence=0.8,
    ))

    await repo.mark_used_in_final([ev_id])
    items = await repo.get_evidence_for_run(run_id, used_in_final=True)
    assert len(items) == 1
    assert items[0].id == ev_id


@pytest.mark.asyncio
async def test_log_step(repo):
    run_id = await repo.create_run("test", "2099-01-01T00:00:00Z")
    step_id = await repo.log_step(
        run_id, 1, "EVIDENCE_GATHERING",
        reasoning_summary="Testing step log",
        elapsed_ms=500,
    )
    assert step_id

    steps = await repo.get_steps_for_run(run_id)
    assert len(steps) == 1
    assert steps[0].reasoning_summary == "Testing step log"
