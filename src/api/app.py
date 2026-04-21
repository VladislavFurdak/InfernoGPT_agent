"""FastAPI application factory with lifespan management."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

# Ensure Ollama runs parallel inference by default
os.environ.setdefault("OLLAMA_NUM_PARALLEL", "2")

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from config.settings import settings as app_settings
from src.api.routes_evidence import router as evidence_router
from src.api.routes_health import router as health_router
from src.api.routes_research import router as research_router
from src.evidence_store.database import init_db
from src.llm.client import LLMClient
from src.logging_.logger import setup_logging
from src.tools.evidence import evidence_write
from src.tools.notes import notes_read, notes_write
from src.tools.python_exec import python_exec
from src.tools.registry import ToolRegistry
from src.tools.web_fetch import web_fetch
from src.tools.web_search import web_search

# Global instances
llm_client: LLMClient | None = None
tool_registry: ToolRegistry | None = None


def create_tool_registry() -> ToolRegistry:
    """Create and populate the tool registry."""
    registry = ToolRegistry()
    registry.register("web_search", web_search)
    registry.register("web_fetch", web_fetch)
    registry.register("python_exec", python_exec)
    registry.register("evidence_write", evidence_write)
    registry.register("notes_write", notes_write)
    registry.register("notes_read", notes_read)
    return registry


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown."""
    global llm_client, tool_registry

    setup_logging()

    # Initialize database
    await init_db()

    # Zombie cleanup: mark stale "running" runs as interrupted and delete their data
    await _cleanup_zombie_runs()

    # Create LLM client and tool registry
    llm_client = LLMClient()
    tool_registry = create_tool_registry()

    yield

    # Graceful shutdown: cancel all active research tasks
    await _shutdown_active_sessions()

    if llm_client:
        await llm_client.close()


async def _cleanup_zombie_runs() -> None:
    """On startup, find runs stuck in 'running' and clean them up.

    These are zombies from a previous crash or deploy.
    Deletes all evidence + steps for interrupted runs so they don't pollute the DB.
    """
    from datetime import datetime, timezone

    from sqlalchemy import select, delete

    from src.evidence_store.database import get_session
    from src.evidence_store.models import ResearchRun, Evidence, StepLog
    from src.logging_.logger import get_logger

    logger = get_logger(__name__)

    db = await get_session()
    try:
        # Find all zombie runs
        result = await db.execute(
            select(ResearchRun).where(ResearchRun.status == "running")
        )
        zombies = result.scalars().all()

        if not zombies:
            return

        zombie_ids = [z.id for z in zombies]
        logger.warning(
            "zombie_cleanup",
            count=len(zombie_ids),
            run_ids=zombie_ids,
        )

        # Delete evidence and steps for zombie runs
        for run_id in zombie_ids:
            await db.execute(
                delete(Evidence).where(Evidence.run_id == run_id)
            )
            await db.execute(
                delete(StepLog).where(StepLog.run_id == run_id)
            )

        # Mark runs as interrupted
        now = datetime.now(timezone.utc).isoformat()
        for z in zombies:
            z.status = "interrupted"
            z.finished_at = now
            z.final_answer = (
                '{"answer_text": "Research was interrupted by server restart.", '
                '"claims": [], "overall_confidence": 0.0, '
                '"caveats": ["Session interrupted by deployment/restart."]}'
            )

        await db.commit()
        logger.info("zombie_cleanup_done", cleaned=len(zombie_ids))

    except Exception as e:
        logger.error("zombie_cleanup_failed", error=str(e))
        await db.rollback()
    finally:
        await db.close()


async def _shutdown_active_sessions() -> None:
    """On shutdown, cancel all running research tasks and mark as interrupted."""
    from datetime import datetime, timezone

    from src.api.routes_research import _running_tasks, _step_queues
    from src.evidence_store.database import get_session
    from src.evidence_store.repository import EvidenceRepository
    from src.logging_.logger import get_logger

    logger = get_logger(__name__)

    if not _running_tasks:
        return

    run_ids = list(_running_tasks.keys())
    logger.warning("shutdown_cancelling_tasks", count=len(run_ids), run_ids=run_ids)

    # Cancel all tasks
    for run_id, task in _running_tasks.items():
        task.cancel()

    # Send error event to SSE queues
    for run_id, queue in _step_queues.items():
        try:
            await queue.put({
                "type": "error",
                "run_id": run_id,
                "error": "Server is restarting. Your research session was interrupted.",
            })
        except Exception:
            pass

    # Mark in DB
    now = datetime.now(timezone.utc).isoformat()
    for run_id in run_ids:
        try:
            db = await get_session()
            try:
                repo = EvidenceRepository(db)
                await repo.update_run(
                    run_id,
                    status="interrupted",
                    finished_at=now,
                )
            finally:
                await db.close()
        except Exception as e:
            logger.error("shutdown_mark_failed", run_id=run_id, error=str(e))

    logger.info("shutdown_complete", cancelled=len(run_ids))


def create_app() -> FastAPI:
    """Create the FastAPI application."""
    app = FastAPI(
        title="ResearchCore",
        description="High-reliability deep research agent with evidence-gated output",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Token auth middleware
    @app.middleware("http")
    async def verify_api_token(request: Request, call_next):
        if app_settings.api_token and request.url.path != "/health":
            auth = request.headers.get("Authorization", "")
            if auth != f"Bearer {app_settings.api_token}":
                return JSONResponse(status_code=401, content={"error": "unauthorized"})
        return await call_next(request)

    app.include_router(research_router, prefix="/research", tags=["research"])
    app.include_router(evidence_router, prefix="/research", tags=["evidence"])
    app.include_router(health_router, tags=["health"])

    return app


app = create_app()
