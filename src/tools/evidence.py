"""Evidence write tool — stores evidence via the repository."""

from __future__ import annotations

from typing import Any

from src.evidence_store.schemas import EvidenceCreate
from src.tools.registry import ToolResult


async def evidence_write(arguments: dict[str, Any], **kwargs) -> ToolResult:
    """Store a normalized evidence item.

    Requires 'repo' (EvidenceRepository), 'run_id', and 'step_number' in kwargs.
    """
    repo = kwargs.get("repo")
    run_id = kwargs.get("run_id")
    step_number = kwargs.get("step_number", 0)

    if not repo or not run_id:
        return ToolResult(success=False, error="Missing repo or run_id context")

    try:
        item = EvidenceCreate(
            claim=arguments.get("claim", ""),
            claim_type=arguments.get("claim_type", "UNKNOWN"),
            source_type=arguments.get("source_type", "web"),
            source_url=arguments.get("source_ref", arguments.get("source_url")),
            source_title=arguments.get("source_title"),
            support_strength=arguments.get("support_strength", "moderate"),
            notes=arguments.get("notes"),
            confidence=arguments.get("confidence", 0.5),
        )

        ev_id = await repo.add_evidence(run_id, step_number, item)
        return ToolResult(
            success=True,
            data={"evidence_id": ev_id, "claim": item.claim[:100]},
        )
    except Exception as e:
        return ToolResult(success=False, error=f"Evidence write failed: {e}")
