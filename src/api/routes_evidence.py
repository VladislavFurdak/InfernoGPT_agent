"""Evidence query endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from src.evidence_store.database import get_session
from src.evidence_store.repository import EvidenceRepository

router = APIRouter()


@router.get("/{run_id}/evidence")
async def get_evidence(
    run_id: str,
    quality_tier: str | None = Query(None, description="Filter by quality tier"),
    used_in_final: bool | None = Query(None, description="Filter by used in final answer"),
):
    """Get all evidence items for a research run, with optional filtering."""
    db_session = await get_session()
    try:
        repo = EvidenceRepository(db_session)
        items = await repo.get_evidence_for_run(
            run_id,
            quality_tier=quality_tier,
            used_in_final=used_in_final,
        )
        return {
            "run_id": run_id,
            "count": len(items),
            "items": [item.model_dump() for item in items],
        }
    finally:
        await db_session.close()


@router.get("/{run_id}/evidence/summary")
async def get_evidence_summary(run_id: str):
    """Get a compact evidence summary for a research run."""
    db_session = await get_session()
    try:
        repo = EvidenceRepository(db_session)
        summary = await repo.get_evidence_summary(run_id)
        return summary.model_dump()
    finally:
        await db_session.close()
