"""Research endpoints: start, status, stream, cancel."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

import traceback

from config.settings import settings
from src.api import app as app_module
from src.formatters import format_answer_markdown
from src.logging_.logger import get_logger

logger = get_logger(__name__)
from src.evidence_store.database import get_session
from src.evidence_store.repository import EvidenceRepository
from src.llm.response_parser import FinalAnswer
from src.orchestrator.runner import ResearchRunner

router = APIRouter()

# Track running tasks for cancellation and streaming
_running_tasks: dict[str, asyncio.Task] = {}
_step_queues: dict[str, asyncio.Queue] = {}

# ---------------------------------------------------------------------------
# Session limiter — prevents GPU overload from too many concurrent sessions
# ---------------------------------------------------------------------------
_active_deep: int = 0
_active_fast: int = 0
_session_lock: asyncio.Lock | None = None


def _get_session_lock() -> asyncio.Lock:
    """Lazy-init session lock (must be created inside event loop)."""
    global _session_lock
    if _session_lock is None:
        _session_lock = asyncio.Lock()
    return _session_lock


def get_session_stats() -> dict[str, int]:
    """Return current session statistics (for health/monitoring)."""
    return {
        "active_deep": _active_deep,
        "active_fast": _active_fast,
        "max_deep": settings.max_deep_sessions,
        "max_fast": settings.max_fast_sessions,
    }


async def _acquire_session_slot(mode: str) -> str | None:
    """Atomically check limit and increment counter.

    Returns error message if limit reached, None on success.
    """
    global _active_deep, _active_fast
    async with _get_session_lock():
        if mode == "deep":
            if _active_deep >= settings.max_deep_sessions:
                return (
                    f"Server is busy: {_active_deep}/{settings.max_deep_sessions} deep research sessions active. "
                    f"Please wait for a session to complete or use fast mode."
                )
            _active_deep += 1
        elif mode == "fast":
            if _active_fast >= settings.max_fast_sessions:
                return (
                    f"Server is busy: {_active_fast}/{settings.max_fast_sessions} fast sessions active. "
                    f"Please try again in a few seconds."
                )
            _active_fast += 1
    return None


async def _release_session_slot(mode: str) -> None:
    """Atomically decrement session counter."""
    global _active_deep, _active_fast
    async with _get_session_lock():
        if mode == "deep":
            _active_deep = max(0, _active_deep - 1)
        elif mode == "fast":
            _active_fast = max(0, _active_fast - 1)


class ResearchRequest(BaseModel):
    query: str
    deadline_minutes: int = 20  # ignored — always overridden by server settings
    mode: str = "deep"  # "fast" or "deep"
    # Off by default — matches settings.critic_enabled_default.
    # Clients opt in per request when they want the adversarial review pass.
    critic_enabled: bool | None = None


class ResearchResponse(BaseModel):
    run_id: str
    status: str
    stream_url: str


@router.post("", response_model=ResearchResponse)
async def start_research(request: ResearchRequest):
    """Start a new research task.

    Creates the run record first (so run_id is known immediately),
    then launches the orchestrator loop in the background.
    """
    llm = app_module.llm_client
    tools = app_module.tool_registry
    if not llm or not tools:
        raise HTTPException(503, "Service not initialized")

    # Atomically check limit and reserve a slot
    limit_error = await _acquire_session_slot(request.mode)
    if limit_error:
        raise HTTPException(429, limit_error)
    # From this point, we MUST release the slot if anything fails before the
    # background task takes over responsibility for releasing it.
    slot_transferred = False

    try:
        # Deadline is always controlled server-side — ignore any client value
        request.deadline_minutes = settings.default_deadline_minutes

        # Check LLM connectivity before starting
        if not await llm.health_check():
            raise HTTPException(
                502,
                "LLM model is unreachable. Check that Ollama is running and the tunnel is active.",
            )

        # Pre-create the run record so we have the run_id immediately
        db_session = await get_session()
        try:
            repo = EvidenceRepository(db_session)
            deadline_at = (
                datetime.now(timezone.utc) + timedelta(minutes=request.deadline_minutes)
            ).isoformat()
            run_id = await repo.create_run(
                query=request.query,
                deadline_at=deadline_at,
                config_snapshot={
                    "deadline_minutes": request.deadline_minutes,
                    "mode": request.mode,
                },
            )
        finally:
            await db_session.close()

        # Create SSE queue
        queue: asyncio.Queue = asyncio.Queue()

        async def on_step(event: dict):
            await queue.put(event)

        # Immediately emit "started" so frontend gets instant feedback
        await queue.put({
            "type": "started",
            "run_id": run_id,
            "query": request.query,
            "deadline_minutes": request.deadline_minutes,
            "mode": request.mode,
        })
    except Exception:
        # Setup failed — release the slot we reserved
        await _release_session_slot(request.mode)
        raise

    if request.mode == "fast":
        async def run_fast_task():
            # Slot already acquired in _acquire_session_slot above
            try:
                logger.info("fast_mode_start", run_id=run_id, query=request.query, active_fast=_active_fast)

                # Log LLM request to step_log
                db = await get_session()
                try:
                    repo = EvidenceRepository(db)
                    await repo.log_step(
                        run_id=run_id,
                        step_number=0,
                        phase="FAST_LLM_CALL",
                        llm_request={"prompt": request.query, "max_tokens": settings.fast_max_tokens, "stream": True},
                    )
                finally:
                    await db.close()

                import time
                start = time.monotonic()
                full_response = []
                stream = await llm.generate_stream(
                    prompt=request.query,
                    max_tokens=settings.fast_max_tokens,
                    num_ctx=settings.fast_num_ctx,
                )
                async for token in stream:
                    full_response.append(token)
                    await queue.put({
                        "type": "token",
                        "run_id": run_id,
                        "token": token,
                    })
                elapsed_ms = int((time.monotonic() - start) * 1000)
                answer_text = "".join(full_response)
                logger.info("fast_mode_done", run_id=run_id, answer_len=len(answer_text), elapsed_ms=elapsed_ms)

                final = FinalAnswer(
                    answer_text=answer_text,
                    claims=[],
                    overall_confidence=0.5,
                    caveats=["Fast mode: direct LLM response without evidence-based research."],
                )

                # Log LLM response and save final answer
                db = await get_session()
                try:
                    repo = EvidenceRepository(db)
                    await repo.log_step(
                        run_id=run_id,
                        step_number=1,
                        phase="FAST_LLM_RESPONSE",
                        llm_response=answer_text,
                        elapsed_ms=elapsed_ms,
                    )
                    await repo.update_run(
                        run_id,
                        status="completed",
                        final_answer=final.model_dump_json(),
                        finished_at=datetime.now(timezone.utc).isoformat(),
                    )
                finally:
                    await db.close()

                await queue.put({
                    "type": "done",
                    "run_id": run_id,
                    "answer": answer_text,
                    # Same Markdown rendering the CLI and /markdown endpoint produce.
                    "answer_markdown": format_answer_markdown(
                        final, run_id, elapsed_ms / 1000.0,
                    ),
                    "claims": [],
                    "overall_confidence": final.overall_confidence,
                    "caveats": final.caveats,
                })
            except asyncio.CancelledError:
                logger.warning("fast_mode_cancelled", run_id=run_id)
                await queue.put({"type": "cancelled", "run_id": run_id})
            except Exception as e:
                error_msg = f"{type(e).__name__}: {e}"
                tb = traceback.format_exc()
                logger.error("fast_mode_error", run_id=run_id, error=error_msg, traceback=tb)
                try:
                    db = await get_session()
                    try:
                        repo = EvidenceRepository(db)
                        await repo.log_step(
                            run_id=run_id,
                            step_number=0,
                            phase="FAST_ERROR",
                            error=f"{error_msg}\n{tb}",
                        )
                    finally:
                        await db.close()
                except Exception:
                    pass
                await queue.put({"type": "error", "run_id": run_id, "error": error_msg})
            finally:
                await _release_session_slot("fast")

        task = asyncio.create_task(run_fast_task())
    else:
        runner = ResearchRunner(
            llm=llm, tools=tools, on_step=on_step,
            critic_enabled=request.critic_enabled,
        )

        async def run_task():
            # Slot already acquired in _acquire_session_slot above
            import time as _time
            task_start = _time.monotonic()
            try:
                logger.info(
                    "deep_mode_start",
                    run_id=run_id, query=request.query,
                    active_deep=_active_deep,
                    critic_enabled=bool(request.critic_enabled),
                )
                _run_id, final = await runner.run(
                    request.query, request.deadline_minutes,
                    run_id=run_id, critic_enabled=request.critic_enabled,
                )
                elapsed = _time.monotonic() - task_start
                logger.info("deep_mode_done", run_id=run_id, confidence=final.overall_confidence)
                await queue.put({
                    "type": "done",
                    "run_id": _run_id,
                    "answer": final.answer_text,
                    # Same Markdown report that the CLI and /markdown endpoint render —
                    # clients can display this directly without re-formatting.
                    "answer_markdown": format_answer_markdown(final, _run_id, elapsed),
                    "claims": [
                        {
                            "statement": c.statement,
                            "confidence": c.confidence,
                            "evidence_ids": c.evidence_ids,
                            "claim_type": c.claim_type.value,
                        }
                        for c in final.claims
                    ],
                    "overall_confidence": final.overall_confidence,
                    "caveats": final.caveats,
                })
            except asyncio.CancelledError:
                logger.warning("deep_mode_cancelled", run_id=run_id)
                await queue.put({"type": "cancelled", "run_id": run_id})
            except Exception as e:
                error_msg = f"{type(e).__name__}: {e}"
                tb = traceback.format_exc()
                logger.error("deep_mode_error", run_id=run_id, error=error_msg, traceback=tb)
                await queue.put({"type": "error", "run_id": run_id, "error": error_msg})
            finally:
                await _release_session_slot("deep")

        task = asyncio.create_task(run_task())

    _running_tasks[run_id] = task
    _step_queues[run_id] = queue

    def _task_done_cleanup(t: asyncio.Task) -> None:
        """Guaranteed cleanup when task ends (success, error, or cancel)."""
        _running_tasks.pop(run_id, None)
        _step_queues.pop(run_id, None)

    task.add_done_callback(_task_done_cleanup)

    return ResearchResponse(
        run_id=run_id,
        status="running",
        stream_url=f"/research/{run_id}/stream",
    )


@router.get("/{run_id}")
async def get_research_status(run_id: str):
    """Get research run status and final answer."""
    db_session = await get_session()
    try:
        repo = EvidenceRepository(db_session)
        status = await repo.get_run_status(run_id)
        if not status:
            raise HTTPException(404, f"Run {run_id} not found")
        return status
    finally:
        await db_session.close()


@router.get("/{run_id}/stream")
async def stream_research(run_id: str):
    """SSE stream of research step events."""
    queue = _step_queues.get(run_id)
    if not queue:
        raise HTTPException(404, f"No active stream for run {run_id}")

    async def event_generator():
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=10)
                event_type = event.get("type", "step")
                yield {"event": event_type, "data": json.dumps(event, default=str)}
                if event_type in ("done", "cancelled", "error"):
                    break
            except asyncio.TimeoutError:
                yield {"event": "ping", "data": "{}"}

    return EventSourceResponse(event_generator())


@router.get("/{run_id}/markdown", response_class=PlainTextResponse)
async def get_research_markdown(run_id: str):
    """Return the final answer rendered as a Markdown research report.

    Identical byte-for-byte to what the CLI prints on ``/last``. Use this
    when embedding into chat UIs, saving to ``.md`` files, or piping through
    ``glow``/``mdcat``. For programmatic access to the structured fields,
    use ``GET /{run_id}`` which returns JSON.
    """
    db_session = await get_session()
    try:
        repo = EvidenceRepository(db_session)
        status = await repo.get_run_status(run_id)
        if not status:
            raise HTTPException(404, f"Run {run_id} not found")
        status_dict = status.model_dump() if hasattr(status, "model_dump") else dict(status)
        raw_final = status_dict.get("final_answer")
        if not raw_final:
            raise HTTPException(
                409,
                f"Run {run_id} has no final_answer yet "
                f"(status={status_dict.get('status')})",
            )
        try:
            final = FinalAnswer.model_validate_json(raw_final)
        except Exception as exc:
            logger.error("markdown_parse_failed", run_id=run_id, error=str(exc))
            raise HTTPException(500, f"Stored final_answer is not valid JSON: {exc}") from exc

        # Elapsed is approximated from DB timestamps (created_at → finished_at)
        # when available; falls back to 0 otherwise.
        elapsed = 0.0
        try:
            from datetime import datetime
            started = status_dict.get("started_at") or status_dict.get("created_at")
            finished = status_dict.get("finished_at")
            if started and finished:
                elapsed = (
                    datetime.fromisoformat(finished.replace("Z", "+00:00"))
                    - datetime.fromisoformat(started.replace("Z", "+00:00"))
                ).total_seconds()
        except Exception:
            pass

        md = format_answer_markdown(final, run_id, elapsed)
        return PlainTextResponse(
            content=md,
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": f'inline; filename="run_{run_id[:8]}.md"',
            },
        )
    finally:
        await db_session.close()


@router.get("/{run_id}/steps")
async def get_research_steps(run_id: str):
    """Get full step log for a research run."""
    db_session = await get_session()
    try:
        repo = EvidenceRepository(db_session)
        steps = await repo.get_steps_for_run(run_id)
        return {"steps": [s.model_dump() for s in steps]}
    finally:
        await db_session.close()


@router.get("/{run_id}/logs")
async def get_research_logs(run_id: str):
    """Get full logs for a research run — includes LLM requests, responses, tool calls, errors."""
    db_session = await get_session()
    try:
        repo = EvidenceRepository(db_session)
        logs = await repo.get_full_logs_for_run(run_id)
        if not logs:
            raise HTTPException(404, f"No logs for run {run_id}")
        return {"run_id": run_id, "logs": logs}
    finally:
        await db_session.close()


@router.get("/{run_id}/dump", response_class=PlainTextResponse)
async def get_research_dump(run_id: str):
    """Get complete dump of a research run — same format as sqlite3 -json output.

    Returns raw JSON sections: run metadata, full step log, and evidence.
    """
    db_session = await get_session()
    try:
        repo = EvidenceRepository(db_session)

        run_status = await repo.get_run_status(run_id)
        if not run_status:
            raise HTTPException(404, f"Run {run_id} not found")

        steps = await repo.get_full_logs_for_run(run_id)
        evidence = await repo.get_evidence_for_run(run_id)

        # Same format as: sqlite3 -json ... with section headers
        sep = "=" * 42
        parts: list[str] = []

        # Run
        parts.append(sep)
        parts.append(f"RUN: {run_id}")
        parts.append(sep)
        if hasattr(run_status, "model_dump"):
            rs = run_status.model_dump()
        elif isinstance(run_status, dict):
            rs = run_status
        else:
            rs = {"raw": str(run_status)}
        parts.append(json.dumps([rs], ensure_ascii=False, indent=None))

        # Step log
        parts.append("")
        parts.append(sep)
        parts.append("STEP LOG")
        parts.append(sep)
        parts.append(json.dumps(steps, ensure_ascii=False, indent=None))

        # Evidence
        parts.append("")
        parts.append(sep)
        parts.append("EVIDENCE")
        parts.append(sep)
        ev_list = [e.model_dump() for e in evidence]
        parts.append(json.dumps(ev_list, ensure_ascii=False, indent=None))

        # Final answer
        parts.append("")
        parts.append(sep)
        parts.append("FINAL ANSWER")
        parts.append(sep)
        final = rs.get("final_answer", "") if isinstance(rs, dict) else ""
        parts.append(final or "")

        parts.append("")

        return PlainTextResponse(
            content="\n".join(parts),
            headers={"Content-Disposition": f'attachment; filename="run_{run_id}.txt"'},
        )
    finally:
        await db_session.close()


@router.delete("/{run_id}")
async def cancel_research(run_id: str):
    """Cancel a running research task."""
    task = _running_tasks.get(run_id)
    if not task:
        # Task not in memory — might be a zombie in DB, clean it up
        db_session = await get_session()
        try:
            repo = EvidenceRepository(db_session)
            status = await repo.get_run_status(run_id)
            if not status:
                raise HTTPException(404, f"Run {run_id} not found")
            if isinstance(status, dict) and status.get("status") == "running":
                await repo.update_run(
                    run_id,
                    status="cancelled",
                    finished_at=datetime.now(timezone.utc).isoformat(),
                )
                return {"status": "cancelled", "run_id": run_id}
            raise HTTPException(404, f"No running task for {run_id}")
        finally:
            await db_session.close()

    task.cancel()
    # Dict cleanup and slot release handled by task's finally block + done_callback

    # Update DB status
    db_session = await get_session()
    try:
        repo = EvidenceRepository(db_session)
        await repo.update_run(
            run_id,
            status="cancelled",
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
    finally:
        await db_session.close()

    return {"status": "cancelled", "run_id": run_id}
