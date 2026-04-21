"""Async CRUD operations for the evidence store."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from urllib.parse import urlparse

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.evidence_store.models import Evidence, ResearchRun, StepLog
from src.evidence_store.schemas import (
    EvidenceCreate,
    EvidenceItem,
    EvidenceSummary,
    ResearchRunStatus,
    StepLogItem,
)
from src.logging_.logger import get_logger

logger = get_logger(__name__)

# --- Source quality auto-classification ---

TIER_1_DOMAINS = {
    "gov", "edu", "mil",
    "ieee.org", "acm.org", "nature.com", "arxiv.org", "sciencedirect.com",
    "springer.com", "wiley.com", "pnas.org", "nih.gov", "who.int",
    "w3.org", "ietf.org", "iso.org", "rfc-editor.org",
}

TIER_2_DOMAINS = {
    "stackoverflow.com", "medium.com", "dev.to", "hackernews.com",
    "docs.microsoft.com", "learn.microsoft.com", "cloud.google.com",
    "docs.aws.amazon.com", "developer.mozilla.org", "en.wikipedia.org",
    "github.com", "gitlab.com", "readthedocs.io",
    "techcrunch.com", "arstechnica.com", "theregister.com",
}


def classify_quality_tier(source_url: str | None, source_type: str) -> str:
    """Auto-classify evidence quality tier based on source."""
    if source_type == "computation":
        return "tier_1"
    if not source_url:
        return "tier_3"

    try:
        domain = urlparse(source_url).hostname or ""
    except Exception:
        return "tier_3"

    # Check TLD
    parts = domain.split(".")
    tld = parts[-1] if parts else ""
    if tld in ("gov", "edu", "mil"):
        return "tier_1"

    # Check full domain and parent domains
    for i in range(len(parts)):
        check = ".".join(parts[i:])
        if check in TIER_1_DOMAINS:
            return "tier_1"
        if check in TIER_2_DOMAINS:
            return "tier_2"

    return "tier_3"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return str(uuid.uuid4())


class EvidenceRepository:
    """Async CRUD for evidence store."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    # --- Research Runs ---

    async def create_run(
        self,
        query: str,
        deadline_at: str,
        config_snapshot: dict | None = None,
    ) -> str:
        """Create a new research run. Returns run_id."""
        run_id = _new_id()
        run = ResearchRun(
            id=run_id,
            query=query,
            status="running",
            current_phase="INTAKE",
            step_count=0,
            started_at=_now_iso(),
            deadline_at=deadline_at,
            config_snapshot=json.dumps(config_snapshot) if config_snapshot else None,
            created_at=_now_iso(),
        )
        self.session.add(run)
        await self.session.commit()
        logger.info("run_created", run_id=run_id, query=query[:100])
        return run_id

    async def get_run(self, run_id: str) -> ResearchRun | None:
        result = await self.session.execute(
            select(ResearchRun).where(ResearchRun.id == run_id)
        )
        return result.scalar_one_or_none()

    async def get_run_status(self, run_id: str) -> ResearchRunStatus | None:
        run = await self.get_run(run_id)
        if not run:
            return None
        return ResearchRunStatus(
            id=run.id,
            query=run.query,
            status=run.status,
            current_phase=run.current_phase,
            step_count=run.step_count,
            started_at=run.started_at,
            deadline_at=run.deadline_at,
            finished_at=run.finished_at,
            final_answer=run.final_answer,
        )

    async def update_run(self, run_id: str, **kwargs) -> None:
        await self.session.execute(
            update(ResearchRun).where(ResearchRun.id == run_id).values(**kwargs)
        )
        await self.session.commit()

    # --- Evidence ---

    async def add_evidence(
        self,
        run_id: str,
        step_number: int,
        item: EvidenceCreate,
    ) -> str:
        """Add evidence item. Returns evidence ID."""
        ev_id = f"ev_{uuid.uuid4().hex[:8]}"
        quality = item.quality_tier or classify_quality_tier(item.source_url, item.source_type)

        ev = Evidence(
            id=ev_id,
            run_id=run_id,
            step_number=step_number,
            claim=item.claim,
            claim_type=item.claim_type,
            source_url=item.source_url,
            source_title=item.source_title,
            source_publisher=item.source_publisher,
            source_date=item.source_date,
            source_type=item.source_type,
            excerpt_summary=item.excerpt_summary,
            quality_tier=quality,
            confidence=item.confidence,
            support_strength=item.support_strength,
            notes=item.notes,
            used_in_final=0,
            created_at=_now_iso(),
        )
        self.session.add(ev)
        await self.session.commit()
        logger.info("evidence_added", ev_id=ev_id, run_id=run_id, claim=item.claim[:80])
        return ev_id

    async def get_evidence_for_run(
        self,
        run_id: str,
        quality_tier: str | None = None,
        used_in_final: bool | None = None,
    ) -> list[EvidenceItem]:
        stmt = select(Evidence).where(Evidence.run_id == run_id)
        if quality_tier:
            stmt = stmt.where(Evidence.quality_tier == quality_tier)
        if used_in_final is not None:
            stmt = stmt.where(Evidence.used_in_final == (1 if used_in_final else 0))
        result = await self.session.execute(stmt)
        rows = result.scalars().all()
        return [
            EvidenceItem(
                id=r.id,
                run_id=r.run_id,
                step_number=r.step_number,
                claim=r.claim,
                claim_type=r.claim_type,
                source_url=r.source_url,
                source_title=r.source_title,
                source_publisher=r.source_publisher,
                source_date=r.source_date,
                source_type=r.source_type,
                excerpt_summary=r.excerpt_summary,
                quality_tier=r.quality_tier,
                confidence=r.confidence,
                support_strength=r.support_strength,
                notes=r.notes,
                used_in_final=bool(r.used_in_final),
                created_at=r.created_at,
            )
            for r in rows
        ]

    async def get_evidence_by_id(self, evidence_id: str) -> EvidenceItem | None:
        result = await self.session.execute(
            select(Evidence).where(Evidence.id == evidence_id)
        )
        r = result.scalar_one_or_none()
        if not r:
            return None
        return EvidenceItem(
            id=r.id, run_id=r.run_id, step_number=r.step_number,
            claim=r.claim, claim_type=r.claim_type,
            source_url=r.source_url, source_title=r.source_title,
            source_publisher=r.source_publisher, source_date=r.source_date,
            source_type=r.source_type, excerpt_summary=r.excerpt_summary,
            quality_tier=r.quality_tier, confidence=r.confidence,
            support_strength=r.support_strength, notes=r.notes,
            used_in_final=bool(r.used_in_final), created_at=r.created_at,
        )

    async def mark_used_in_final(self, evidence_ids: list[str]) -> None:
        if not evidence_ids:
            return
        await self.session.execute(
            update(Evidence)
            .where(Evidence.id.in_(evidence_ids))
            .values(used_in_final=1)
        )
        await self.session.commit()

    async def get_evidence_summary(self, run_id: str) -> EvidenceSummary:
        items = await self.get_evidence_for_run(run_id)
        if not items:
            return EvidenceSummary()

        tier_counts = {"tier_1": 0, "tier_2": 0, "tier_3": 0}
        total_conf = 0.0
        for item in items:
            tier_counts[item.quality_tier] = tier_counts.get(item.quality_tier, 0) + 1
            total_conf += item.confidence

        # Top claims: highest confidence, up to 5
        sorted_items = sorted(items, key=lambda x: x.confidence, reverse=True)
        top_claims = [f"[{it.id}] {it.claim[:80]}" for it in sorted_items[:5]]

        return EvidenceSummary(
            total_count=len(items),
            tier_1_count=tier_counts["tier_1"],
            tier_2_count=tier_counts["tier_2"],
            tier_3_count=tier_counts["tier_3"],
            top_claims=top_claims,
            avg_confidence=round(total_conf / len(items), 2),
        )

    # --- Step Log ---

    async def log_step(
        self,
        run_id: str,
        step_number: int,
        phase: str,
        llm_request: dict | None = None,
        llm_response: str | None = None,
        parsed_response: dict | None = None,
        tool_name: str | None = None,
        tool_args: dict | None = None,
        tool_result: dict | None = None,
        reasoning_summary: str | None = None,
        elapsed_ms: int | None = None,
        error: str | None = None,
    ) -> str:
        step_id = _new_id()
        step = StepLog(
            id=step_id,
            run_id=run_id,
            step_number=step_number,
            phase=phase,
            llm_request=json.dumps(llm_request) if llm_request else None,
            llm_response=llm_response,
            parsed_response=json.dumps(parsed_response) if parsed_response else None,
            tool_name=tool_name,
            tool_args=json.dumps(tool_args) if tool_args else None,
            tool_result=json.dumps(tool_result) if tool_result else None,
            reasoning_summary=reasoning_summary,
            elapsed_ms=elapsed_ms,
            error=error,
            created_at=_now_iso(),
        )
        self.session.add(step)
        await self.session.commit()
        return step_id

    async def get_steps_for_run(self, run_id: str) -> list[StepLogItem]:
        result = await self.session.execute(
            select(StepLog)
            .where(StepLog.run_id == run_id)
            .order_by(StepLog.step_number)
        )
        rows = result.scalars().all()
        return [
            StepLogItem(
                id=r.id, run_id=r.run_id, step_number=r.step_number,
                phase=r.phase, tool_name=r.tool_name,
                reasoning_summary=r.reasoning_summary,
                elapsed_ms=r.elapsed_ms, error=r.error, created_at=r.created_at,
            )
            for r in rows
        ]

    async def get_full_logs_for_run(self, run_id: str) -> list[dict]:
        """Get full step logs including LLM request/response, tool calls, and errors."""
        result = await self.session.execute(
            select(StepLog)
            .where(StepLog.run_id == run_id)
            .order_by(StepLog.step_number)
        )
        rows = result.scalars().all()
        return [
            {
                "id": r.id,
                "run_id": r.run_id,
                "step_number": r.step_number,
                "phase": r.phase,
                "llm_request": json.loads(r.llm_request) if r.llm_request else None,
                "llm_response": r.llm_response,
                "parsed_response": json.loads(r.parsed_response) if r.parsed_response else None,
                "tool_name": r.tool_name,
                "tool_args": json.loads(r.tool_args) if r.tool_args else None,
                "tool_result": json.loads(r.tool_result) if r.tool_result else None,
                "reasoning_summary": r.reasoning_summary,
                "elapsed_ms": r.elapsed_ms,
                "error": r.error,
                "created_at": r.created_at,
            }
            for r in rows
        ]
