"""Main orchestrator loop: the core of ResearchCore."""

from __future__ import annotations

import asyncio
import json
import time
import traceback
from datetime import datetime, timedelta, timezone
from typing import Any

from config.settings import settings
from src.evidence_store.database import get_session
from src.evidence_store.repository import EvidenceRepository
from src.llm.client import LLMClient
from src.llm.provider import LLMAuthError, LLMConfigError
from src.llm.prompts import build_context_message, get_system_prompt
from src.llm.response_parser import (
    FinalAnswer,
    LLMStepResponse,
    Phase,
    extract_json,
    parse_step_response,
)
from src.llm.schemas import get_schema_for_phase
from src.logging_.logger import get_logger
from src.orchestrator.budget import BudgetManager
from src.orchestrator.query_classifier import QueryComplexity, classify_query, detect_intent, reroute_phase
from src.orchestrator.recovery import RecoveryPolicy
from src.orchestrator.session import Session
from src.orchestrator.state_machine import is_terminal, validate_transition
from src.scratchpad.ledger import Ledger
from src.tools.query_decomposer import deterministic_decompose, parse_stages_response, parse_queries_response
from src.tools.registry import ToolRegistry, ToolResult

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Relevance filtering — uses semantic scoring, not hardcoded blacklists
# ---------------------------------------------------------------------------

from src.tools.relevance import RelevanceScorer

# ---------------------------------------------------------------------------
# Video platform URL filter — these domains return no useful text via Zyte
# ---------------------------------------------------------------------------
_SKIP_FETCH_DOMAINS = {
    "youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be",
    "vimeo.com", "dailymotion.com",
    "tiktok.com", "www.tiktok.com",
    "twitch.tv", "www.twitch.tv",
    "rumble.com",
}


def _should_skip_url(url: str) -> bool:
    """Return True if URL is from a domain that yields no useful text content."""
    try:
        from urllib.parse import urlparse
        host = (urlparse(url).hostname or "").lower()
        return host in _SKIP_FETCH_DOMAINS
    except Exception:
        return False


def _is_junk_search_result(url: str, snippet: str, scorer: RelevanceScorer | None = None) -> bool:
    """Check if search result is irrelevant using semantic relevance scoring.

    If scorer is provided, uses TF-IDF keyword overlap.
    Otherwise falls back to basic heuristic (very short text only).
    """
    if scorer:
        score = scorer.score_with_url(snippet, url)
        return score < scorer.threshold
    # Fallback: only reject extremely short/empty snippets
    return len(snippet.strip()) < 20


# ---------------------------------------------------------------------------
# Retry templates — used when the LLM produces unparseable output
# ---------------------------------------------------------------------------

_RETRY_TEMPLATES: dict[str, str] = {
    "INTAKE": (
        'You are a research agent. Analyze this query and fill in the JSON.\n\n'
        'Query: {query}\n\n'
        'Fill in and return ONLY the JSON:\n'
        '{{"phase": "INTAKE", "goal": "FILL: analyze the query", "reasoning_summary": "FILL: is this simple or complex?", '
        '"tool_request": null, "confidence": 0.2, "done": true, "transition_to": "PLAN", "hypotheses": ["FILL"]}}'
    ),
    "PLAN": (
        'You are a research agent. Create a plan for this query.\n\n'
        'Query: {query}\n\n'
        'Fill in and return ONLY the JSON:\n'
        '{{"phase": "PLAN", "goal": "FILL: plan research", "reasoning_summary": "FILL: research strategy", '
        '"tool_request": null, "confidence": 0.3, "done": true, "transition_to": "EVIDENCE_GATHERING", "hypotheses": ["FILL"]}}'
    ),
    "EVIDENCE_GATHERING": (
        'Return ONLY this JSON (do not change the structure, only fill "goal" and "reasoning_summary"):\n\n'
        '{{"phase": "EVIDENCE_GATHERING", "goal": "Search for {query}", "reasoning_summary": "Searching web for relevant information.", '
        '"tool_request": {{"tool_name": "web_search", "arguments": {{"query": "{query}"}}}}, '
        '"confidence": 0.3, "done": false, "transition_to": null, "hypotheses": []}}'
    ),
    "EVIDENCE_GATHERING_FETCH": (
        'Return ONLY this JSON (do not change the structure):\n\n'
        '{{"phase": "EVIDENCE_GATHERING", "goal": "Fetch page content", "reasoning_summary": "Reading page for detailed information.", '
        '"tool_request": {{"tool_name": "web_fetch", "arguments": {{"url": "{url}"}}}}, '
        '"confidence": 0.4, "done": false, "transition_to": null, "hypotheses": []}}'
    ),
    "EVIDENCE_GATHERING_DONE": (
        'Return ONLY this JSON:\n\n'
        '{{"phase": "EVIDENCE_GATHERING", "goal": "Enough evidence gathered", "reasoning_summary": "Collected sufficient evidence to analyze.", '
        '"tool_request": null, "confidence": 0.5, "done": true, "transition_to": "ANALYSIS", "hypotheses": []}}'
    ),
    "ANALYSIS": (
        'You are a research agent analyzing evidence.\n\n'
        'Query: {query}\n\n'
        'Fill in and return ONLY the JSON:\n'
        '{{"phase": "ANALYSIS", "goal": "FILL: analyze evidence", "reasoning_summary": "FILL: analysis", '
        '"tool_request": null, "confidence": 0.6, "done": true, "transition_to": "SYNTHESIZE", "hypotheses": []}}'
    ),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_retry_prompt(phase: Phase, query: str, session: Session | None = None) -> str:
    """Build a simple retry prompt for the current phase."""
    if phase == Phase.EVIDENCE_GATHERING and session:
        sq = session.current_sub_query if hasattr(session, 'current_sub_query') else None
        search_topic = sq.query if sq else query

        # Suggest web_fetch if we have search results but haven't fetched yet
        if (session.last_tool_result and session.searched_queries
                and not session.fetched_urls):
            try:
                data = json.loads(session.last_tool_result)
                results = data.get("data", {}).get("results", [])
                if not results:
                    results = data.get("results", [])
                if results:
                    url = results[0].get("url", "")
                    if url:
                        return _RETRY_TEMPLATES["EVIDENCE_GATHERING_FETCH"].format(url=url)
            except Exception:
                pass

        varied_query = RecoveryPolicy._get_next_search_query(
            search_topic, session.searched_queries,
        )
        return _RETRY_TEMPLATES["EVIDENCE_GATHERING"].format(query=varied_query)

    template = _RETRY_TEMPLATES.get(phase.value, _RETRY_TEMPLATES["INTAKE"])
    return template.format(query=query[:200])


def _is_bad_response(parsed: LLMStepResponse) -> bool:
    """Check if parsed response is unusable (parse failure or empty)."""
    if parsed.goal.startswith("Parse failed"):
        return True
    if not parsed.goal and not parsed.tool_request and not parsed.done:
        return True
    return False


def _print(msg: str) -> None:
    """Print to console for real-time visibility."""
    print(f"[ResearchCore] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

from src.orchestrator.context_builder import (  # noqa: E402
    ContextBuilderMixin,
    _build_retry_prompt,
    _is_bad_response,
    _print,
)
from src.orchestrator.evidence_gatherer import (  # noqa: E402
    EvidenceGathererMixin,
    _should_skip_url,
    _is_junk_search_result,
)
from src.orchestrator.plan_executor import PlanExecutorMixin  # noqa: E402
from src.orchestrator.quality_control import QualityControlMixin  # noqa: E402


class ResearchRunner(
    EvidenceGathererMixin,
    QualityControlMixin,
    PlanExecutorMixin,
    ContextBuilderMixin,
):
    """Orchestrates a complete research run through the state machine."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        on_step: Any | None = None,
        *,
        critic_enabled: bool | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.on_step = on_step
        # Runner-level default; per-run ``critic_enabled`` in ``run()`` wins.
        # None means: fall back to settings.critic_enabled_default.
        self.critic_enabled_default = (
            settings.critic_enabled_default if critic_enabled is None else critic_enabled
        )

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def run(
        self,
        query: str,
        deadline_minutes: int | None = None,
        run_id: str | None = None,
        *,
        critic_enabled: bool | None = None,
    ) -> tuple[str, FinalAnswer]:
        """Execute a full research run. Returns (run_id, final_answer).

        ``critic_enabled`` controls whether the adversarial critic pass runs
        during the CRITIC phase. Default is off (7B models proved unstable);
        turn on from the CLI (``/critic on``) or API (``critic_enabled=true``)
        when using a capable model.
        """
        budget = BudgetManager.from_minutes(deadline_minutes)

        db_session = await get_session()
        repo = EvidenceRepository(db_session)

        if run_id:
            _print(f"Resuming run {run_id}")
        else:
            deadline_at = (
                datetime.now(timezone.utc)
                + timedelta(minutes=deadline_minutes or settings.default_deadline_minutes)
            ).isoformat()
            run_id = await repo.create_run(query, deadline_at)

        _print(f"START run={run_id} query='{query[:80]}' deadline={deadline_minutes}m")

        # Emit init event immediately
        if self.on_step:
            await self.on_step({
                "type": "init",
                "run_id": run_id,
                "query": query,
                "deadline_minutes": deadline_minutes,
            })

        session = Session(run_id=run_id, query=query)
        # Resolve critic gate: per-run override > runner default > settings.
        session.critic_enabled = (
            self.critic_enabled_default if critic_enabled is None else critic_enabled
        )
        _print(f"  critic_enabled={session.critic_enabled}")
        ledger = Ledger(run_id=run_id)
        ledger.set_compress_callback(self._make_compress_callback())

        try:
            final = await self._main_loop(session, ledger, budget, repo)
            await repo.update_run(
                run_id,
                status="completed",
                current_phase=session.phase.value,
                step_count=session.step_count,
                finished_at=datetime.now(timezone.utc).isoformat(),
                final_answer=final.model_dump_json(),
            )
            _print(
                f"DONE run={run_id} steps={session.step_count} "
                f"confidence={final.overall_confidence} claims={len(final.claims)}"
            )
            return run_id, final

        except asyncio.CancelledError:
            _print(f"CANCELLED run={run_id}")
            await repo.update_run(
                run_id, status="failed",
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            raise
        except Exception as e:
            _print(f"ERROR run={run_id}: {e}")
            traceback.print_exc()
            await repo.update_run(
                run_id, status="failed",
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            raise
        finally:
            await db_session.close()

    # ------------------------------------------------------------------
    # Core loop (dispatch only — logic lives in helpers)
    # ------------------------------------------------------------------

    async def _main_loop(
        self,
        session: Session,
        ledger: Ledger,
        budget: BudgetManager,
        repo: EvidenceRepository,
    ) -> FinalAnswer:
        """The core state machine loop."""
        recovery = RecoveryPolicy()

        while not is_terminal(session.phase) and not session.is_cancelled:
            # --- Budget check ---
            budget_status = budget.check()
            if budget_status.should_finalize:
                _print("  DEADLINE reached — forcing TIMEOUT_FINALIZE")
                session.phase = Phase.TIMEOUT_FINALIZE

            # --- Terminal-like phases ---
            if session.phase in (Phase.FINALIZE, Phase.TIMEOUT_FINALIZE):
                _print(f"  Entering {session.phase.value}...")
                if self.on_step:
                    await self.on_step({
                        "type": "finalize",
                        "evidence_count": len(session.fetched_urls),
                        "phase": session.phase.value,
                    })
                return await self._do_finalize(session, ledger, budget, repo)

            # --- Query decomposition on first entry to EVIDENCE_GATHERING ---
            # Multi-stage REASONING only makes sense for COMPLEX queries.
            # SIMPLE/MODERATE fall through to the regular per-step loop, which
            # issues one targeted search per iteration — far cheaper for fact
            # and focused-multi-step intents.
            if (session.phase == Phase.EVIDENCE_GATHERING
                    and not session.research_stages
                    and session.complexity == QueryComplexity.COMPLEX):
                await self._decompose_query(session)
                await self._execute_research_plan(session, repo)

            # --- Critic phase ---
            if session.phase == Phase.CRITIC:
                # Guard: don't run critic without a candidate answer
                if not session.candidate_answer:
                    # If we've been through SYNTHESIZE already but have no answer,
                    # skip straight to FINALIZE instead of looping back to SYNTHESIZE
                    synth_steps = session.get_phase_steps(Phase.SYNTHESIZE)
                    if synth_steps >= 2:
                        _print(
                            f"  CRITIC skipped — no candidate_answer after "
                            f"{synth_steps} SYNTHESIZE steps, forcing FINALIZE"
                        )
                        session.phase = Phase.FINALIZE
                    else:
                        _print("  CRITIC skipped — no candidate_answer, trying SYNTHESIZE")
                        session.phase = Phase.SYNTHESIZE
                    continue
                await self._handle_critic(session, ledger, budget, repo)
                continue

            # --- Validate phase (completeness check with tool enhancement) ---
            if session.phase == Phase.VALIDATE:
                try:
                    await self._handle_validator(session, ledger, budget, repo)
                except Exception as e:
                    logger.error("validate_phase_crashed", error=str(e))
                    _print(f"  VALIDATE crashed ({e}) — skipping to FINALIZE")
                    session.phase = Phase.FINALIZE
                continue

            # --- Regular phase step ---
            await self._step_regular_phase(
                session, ledger, budget, repo, budget_status, recovery,
            )

        # Safety fallback
        return await self._do_finalize(session, ledger, budget, repo)

    # ------------------------------------------------------------------
    # Regular phase step (the former inline body of _main_loop)
    # ------------------------------------------------------------------

    async def _step_regular_phase(
        self,
        session: Session,
        ledger: Ledger,
        budget: BudgetManager,
        repo: EvidenceRepository,
        budget_status: Any,
        recovery: RecoveryPolicy,
    ) -> None:
        """Execute one LLM step in a non-terminal, non-critic phase."""

        # 1. Build context
        evidence_summary = await repo.get_evidence_summary(session.run_id)
        evidence_text = self._format_evidence_summary(evidence_summary)
        search_history = self._build_search_history(session)

        context_msg = build_context_message(
            query=session.query,
            ledger_summaries=ledger.get_recent_summaries(),
            last_tool_result=session.last_tool_result,
            evidence_summary=evidence_text if evidence_summary.total_count > 0 else None,
            hypotheses=ledger.hypotheses,
            budget_info=budget_status.summary(),
            search_history=search_history,
            critic_feedback=session.critic_issues_summary or None,
            critic_search_queries=session.critic_search_queries or None,
        )
        messages = [
            {"role": "system", "content": get_system_prompt(session.phase)},
            {"role": "user", "content": context_msg},
        ]

        # 2. Call LLM
        step_num = session.increment_step()
        _print(
            f"  Step {step_num} | Phase: {session.phase.value} | "
            f"Budget: {budget_status.remaining_minutes}m left | "
            f"Evidence: {evidence_summary.total_count}"
        )
        step_start = time.monotonic()

        try:
            phase_schema = get_schema_for_phase(session.phase)
            raw_response = await self.llm.step(messages, schema=phase_schema)
            _print(f"    LLM responded ({int((time.monotonic()-step_start)*1000)}ms)")
        except (LLMAuthError, LLMConfigError) as e:
            # Credentials / access problems will never resolve by retrying.
            # Abort the run immediately so the operator gets a clear error
            # instead of burning the whole deadline on a hopeless loop.
            elapsed_ms = int((time.monotonic() - step_start) * 1000)
            _print(f"    FATAL LLM ERROR ({elapsed_ms}ms): {e}")
            await repo.log_step(
                session.run_id, step_num, session.phase.value,
                error=f"FATAL: {type(e).__name__}: {e}", elapsed_ms=elapsed_ms,
            )
            raise RuntimeError(
                f"LLM provider rejected credentials/access: {e}"
            ) from e
        except Exception as e:
            elapsed_ms = int((time.monotonic() - step_start) * 1000)
            _print(f"    LLM ERROR ({elapsed_ms}ms): {e}")
            await repo.log_step(
                session.run_id, step_num, session.phase.value,
                error=str(e), elapsed_ms=elapsed_ms,
            )
            # Count consecutive transient LLM failures. After a small cap we
            # stop crawling forward and force finalize — no point grinding.
            consec = session.retry_counts.get("llm_error", 0) + 1
            session.retry_counts["llm_error"] = consec
            if consec >= settings.max_tool_failures:
                _print(
                    f"    Too many consecutive LLM errors ({consec}/"
                    f"{settings.max_tool_failures}) — forcing TIMEOUT_FINALIZE"
                )
                session.phase = Phase.TIMEOUT_FINALIZE
            return
        else:
            # Successful LLM call resets the transient-error counter.
            session.retry_counts["llm_error"] = 0

        # 3. Parse response — retry once on failure
        parsed = parse_step_response(raw_response, session.phase)
        if _is_bad_response(parsed):
            parsed, raw_response = await self._retry_parse(
                session, parsed, raw_response, step_start,
            )
        elapsed_ms = int((time.monotonic() - step_start) * 1000)

        # 4. Handle parse failure via recovery policy
        if _is_bad_response(parsed):
            forced = await recovery.on_parse_failure(session, repo)
            if forced:
                session.phase = forced
            return
        recovery.record_parse_success()

        # Human-readable step status
        _print(f"  [{step_num}] {parsed.goal[:80]}")
        # Technical details for debug
        logger.debug(
            "step_detail",
            phase=session.phase.value,
            confidence=parsed.confidence,
            done=parsed.done,
            transition=str(parsed.transition_to),
            tool=parsed.tool_request.tool_name if parsed.tool_request else None,
        )

        # 5. Inject tool if needed (EVIDENCE_GATHERING without tool)
        injected = recovery.inject_tool_if_needed(parsed, session)
        if injected:
            parsed.tool_request = injected

        # 6. Execute tool — sanitize search queries before execution
        tool_result: ToolResult | None = None
        if parsed.tool_request:
            if parsed.tool_request.tool_name == "web_search":
                from src.orchestrator.recovery import _sanitize_search_query
                q = parsed.tool_request.arguments.get("query", "")
                parsed.tool_request.arguments["query"] = _sanitize_search_query(q)
            recovery.deduplicate_search(parsed.tool_request, session)
            # Dedup may mark tool as __skip__ when no unique variation exists
            if parsed.tool_request.tool_name == "__skip__":
                parsed.tool_request = None
            else:
                # Sanitize AGAIN after dedup — dedup may substitute a new unsanitized query
                if parsed.tool_request.tool_name == "web_search":
                    from src.orchestrator.recovery import _sanitize_search_query
                    q2 = parsed.tool_request.arguments.get("query", "")
                    parsed.tool_request.arguments["query"] = _sanitize_search_query(q2)
                tool_result = await self._execute_tool(
                    parsed, session, repo, step_num, recovery,
                )
                if tool_result is None:
                    return  # Recovery forced a phase transition

        # 7. Log step (include full LLM prompt for debugging)
        await repo.log_step(
            run_id=session.run_id,
            step_number=step_num,
            phase=session.phase.value,
            llm_request={"messages": messages},
            llm_response=raw_response,
            parsed_response=parsed.model_dump(),
            tool_name=parsed.tool_request.tool_name if parsed.tool_request else None,
            tool_args=parsed.tool_request.arguments if parsed.tool_request else None,
            tool_result=tool_result.model_dump() if tool_result else None,
            reasoning_summary=parsed.reasoning_summary,
            elapsed_ms=elapsed_ms,
        )

        # 8. Update ledger
        ledger.append_step_summary(parsed.reasoning_summary or parsed.goal)
        if parsed.hypotheses:
            ledger.set_hypotheses(parsed.hypotheses)

        # Save candidate answer from SYNTHESIZE/ANALYSIS reasoning.
        # Save even when done=false — if we force-transition to CRITIC,
        # the reasoning_summary IS the best candidate we have.
        if session.phase in (Phase.ANALYSIS, Phase.SYNTHESIZE) and parsed.reasoning_summary:
            session.candidate_answer = parsed.reasoning_summary

        # 9. Compress ledger if needed
        if await ledger.compress_if_needed():
            _print("    Ledger compressed")

        # 10. Phase transition
        if parsed.done or parsed.transition_to:
            next_phase = validate_transition(
                current_phase=session.phase,
                requested_phase=parsed.transition_to,
                has_candidate_answer=session.has_candidate_answer,
                has_evidence=evidence_summary.total_count > 0,
            )

            # 10a. Classify query complexity after INTAKE.
            # Prefer LLM classifier (richer judgement for technical queries);
            # fall back to regex on any failure — crash-safe per CLAUDE.md.
            if session.phase == Phase.INTAKE and settings.routing_enabled:
                from src.orchestrator.llm_classifier import classify_query_llm
                llm_result = await classify_query_llm(session.query, self.llm)
                if llm_result is not None:
                    session.complexity, intent_enum, reason = llm_result
                    session.intent = intent_enum.value
                    _print(
                        f"  ROUTING: complexity={session.complexity.value}, "
                        f"intent={session.intent} (llm: {reason[:80]})"
                    )
                else:
                    session.complexity = classify_query(session.query)
                    session.intent = detect_intent(session.query, session.complexity).value
                    _print(
                        f"  ROUTING: complexity={session.complexity.value}, "
                        f"intent={session.intent} (regex fallback)"
                    )

                # 10a'. Empathy step — what does the user actually want?
                # The resulting brief threads through to the finalizer so
                # sectional generation can condition on the expected answer
                # shape (e.g. include code, avoid repeated analogies).
                # None on failure — finalizer then uses its defaults.
                from src.orchestrator.query_empathy import build_user_brief
                session.user_brief = await build_user_brief(session.query, self.llm)
                if session.user_brief is not None:
                    _print(
                        f"  EMPATHY: shape='{session.user_brief.expected_shape[:70]}' "
                        f"audience={session.user_brief.audience_level or '?'}"
                    )

                # 10a''. Authority profile — who OWNS this topic?
                # One-shot upstream decision: for THIS query, which domains
                # are canonical (Microsoft for C#, IETF for RFCs, etc.).
                # Passed into every source_ranker call so tiering stays
                # consistent across search batches.
                from src.tools.authority_profile import build_authority_profile
                session.authority_profile = await build_authority_profile(
                    session.query, self.llm,
                )
                if session.authority_profile is not None:
                    primaries = ", ".join(
                        a.domain for a in session.authority_profile.primary_authorities[:3]
                    )
                    _print(
                        f"  AUTHORITY: topic='{session.authority_profile.topic[:60]}' "
                        f"primary=[{primaries}]"
                    )

            # 10b. Apply complexity routing — skip disallowed phases
            if settings.routing_enabled and session.complexity != QueryComplexity.COMPLEX:
                routed = reroute_phase(next_phase, session.complexity, session.phase)
                if routed != next_phase:
                    _print(
                        f"  ROUTING: {next_phase.value} → {routed.value} "
                        f"(complexity={session.complexity.value})"
                    )
                    next_phase = routed

            if next_phase != session.phase:
                _print(f"  >>> TRANSITION: {session.phase.value} -> {next_phase.value}")
                if self.on_step:
                    await self.on_step({
                        "type": "phase",
                        "from": session.phase.value,
                        "to": next_phase.value,
                    })
            session.phase = next_phase

        # 11. Phase step limits (use complexity-aware limits)
        forced_phase = recovery.check_phase_limits(session)
        # 11b. Stale goal detection — model repeating same goal
        if not forced_phase:
            forced_phase = recovery.check_stale_goal(parsed, session)
        if forced_phase:
            if (forced_phase == Phase.ANALYSIS
                    and session.phase == Phase.EVIDENCE_GATHERING):
                ev_check = await repo.get_evidence_summary(session.run_id)
                if ev_check.total_count == 0:
                    forced_phase = Phase.TIMEOUT_FINALIZE
            # Apply routing to forced transitions too
            if settings.routing_enabled and session.complexity != QueryComplexity.COMPLEX:
                forced_phase = reroute_phase(forced_phase, session.complexity, session.phase)
            session.phase = forced_phase

        # 12. Persist run state
        await repo.update_run(
            session.run_id,
            current_phase=session.phase.value,
            step_count=session.step_count,
        )

        # 13. Emit SSE event
        if self.on_step:
            await self.on_step({
                "type": "step",
                "step": step_num,
                "phase": session.phase.value,
                "goal": parsed.goal,
                "summary": parsed.reasoning_summary or parsed.goal,
                "tool_used": parsed.tool_request.tool_name if parsed.tool_request else None,
                "tool_args": (parsed.tool_request.arguments if parsed.tool_request else None),
                "confidence": parsed.confidence,
                "done": parsed.done,
                "evidence_count": len(session.fetched_urls),
                "budget_left": budget.check().remaining_minutes,
            })

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------

    async def _execute_tool(
        self,
        parsed: LLMStepResponse,
        session: Session,
        repo: EvidenceRepository,
        step_num: int,
        recovery: RecoveryPolicy,
    ) -> ToolResult | None:
        """Execute the tool from parsed response. Returns None if recovery forced a transition."""
        tr = parsed.tool_request

        # AUTO-DETECT: if model calls web_fetch on a .pdf URL, swap to pdf_read
        if tr.tool_name == "web_fetch":
            url = (tr.arguments.get("url") or "").lower().split("?")[0]
            if url.endswith(".pdf"):
                _print(f"    AUTO-DETECT: .pdf URL detected, switching web_fetch → pdf_read")
                tr.tool_name = "pdf_read"
                tr.arguments = {"url": tr.arguments.get("url", "")}

        _print(
            f"    TOOL: {tr.tool_name}"
            f"({json.dumps(tr.arguments, ensure_ascii=False)[:100]})"
        )

        tool_result = await self.tools.execute(
            tr.tool_name, tr.arguments,
            phase=session.phase,
            repo=repo, run_id=session.run_id, step_number=step_num,
        )

        if tool_result.success:
            preview = str(tool_result.data)[:150] if tool_result.data else "None"
            _print(f"    TOOL result: success=True | {preview}")
        else:
            # Show the reason — crucial for debugging 4xx/5xx from upstream APIs.
            err = tool_result.error or "(no error message)"
            _print(f"    TOOL result: success=False | error: {err[:300]}")

        # Print URLs from search results
        if (tr.tool_name == "web_search"
                and tool_result.success and tool_result.data
                and tool_result.data.get("results")):
            for sr in tool_result.data["results"][:5]:
                url = sr.get("url", "")
                title = sr.get("title", "")[:60]
                if url:
                    _print(f"      -> {title}: {url}")
        elif tr.tool_name == "web_fetch" and tool_result.success:
            url = tr.arguments.get("url", "")
            if url:
                _print(f"      -> Fetched: {url}")

        session.last_tool_result = json.dumps(
            tool_result.model_dump(), ensure_ascii=False, default=str,
        )

        # Track search queries and fetched URLs
        if tr.tool_name == "web_search" and tool_result.success:
            q = tr.arguments.get("query", "")
            if q:
                session.add_searched_query(q)
                sq = session.current_sub_query
                if sq and q.strip().lower() == sq.query.strip().lower():
                    sq.searched = True
        elif tr.tool_name == "web_fetch" and tool_result.success:
            u = tr.arguments.get("url", "")
            if u:
                session.add_fetched_url(u)

        # Auto-save evidence from search results + parallel fetch
        if (tr.tool_name == "web_search"
                and tool_result.success and tool_result.data
                and tool_result.data.get("results")):
            await self._auto_save_search_evidence(
                tool_result.data["results"], session, repo, step_num,
            )

        # Track tool failures
        if not tool_result.success:
            forced = await recovery.on_tool_failure(session, repo)
            if forced:
                session.phase = forced
                return None  # Signal to caller: phase was forced
        else:
            recovery.record_tool_success()

        return tool_result

    async def _auto_save_search_evidence(
        self,
        search_results: list[dict],
        session: Session,
        repo: EvidenceRepository,
        step_num: int,
    ) -> None:
        """Save snippets from search results as evidence and fetch top URLs."""
        from src.evidence_store.schemas import EvidenceCreate
        from src.tools.source_ranker import legacy_tier, rank_sources

        # Ask the LLM to rank the top results by authority + relevance so
        # that T1 (RFC / spec / primary) sources dominate stored evidence
        # even when they rank lower in SERP. The session's authority profile
        # (built once upstream) is passed in as ground truth for who owns
        # the topic, keeping tiering consistent across batches. On failure
        # we proceed with an empty ranking map — evidence still saves with
        # default tiering.
        rankings = await rank_sources(
            session.query,
            search_results[:10],
            self.llm,
            authority_profile=session.authority_profile,
        )

        # Sort results so the highest-authority, most-relevant land first
        # in the 5-item auto-save slice.
        def _score(sr: dict) -> float:
            r = rankings.get(sr.get("url", ""))
            if r is None:
                return 0.0
            tier_weight = {"T1": 1.0, "T2": 0.7, "T3": 0.4, "T4": 0.1}.get(r.tier, 0.4)
            return tier_weight * 0.6 + r.relevance * 0.4

        ordered = sorted(search_results, key=_score, reverse=True) if rankings else search_results

        saved = 0
        seen_urls = set(session.fetched_urls)  # Skip already-fetched URLs
        for sr in ordered[:5]:
            url = sr.get("url", "")
            snippet = sr.get("snippet", sr.get("title", ""))
            if not snippet:
                continue
            # Skip duplicates: same URL already saved as evidence
            if url and url in seen_urls:
                continue
            if url:
                seen_urls.add(url)
            ranked = rankings.get(url)
            quality_tier = legacy_tier(ranked.tier) if ranked else None
            ranker_conf = 0.5 + (ranked.relevance * 0.3 if ranked else 0.0)
            try:
                item = EvidenceCreate(
                    claim=snippet[:300],
                    claim_type="OBSERVED",
                    source_url=url,
                    source_title=sr.get("title", ""),
                    source_date=sr.get("date"),
                    source_type="web",
                    quality_tier=quality_tier,
                    confidence=min(ranker_conf, 0.9),
                )
                await repo.add_evidence(
                    run_id=session.run_id, step_number=step_num, item=item,
                )
                saved += 1
            except Exception as exc:
                _print(f"    Auto-save evidence error: {exc}")
        if saved:
            _print(f"    Auto-saved {saved} evidence items from snippets")

        # Parallel fetch top URLs (skip video platforms — no useful text)
        fetch_urls = [
            sr["url"] for sr in search_results[:3]
            if sr.get("url") and sr["url"] not in session.fetched_urls
            and not _should_skip_url(sr["url"])
        ]
        if fetch_urls:
            _print(f"    PARALLEL FETCH: {len(fetch_urls)} URLs...")
            fetch_results = await self._parallel_fetch(
                fetch_urls, session, repo, step_num,
            )
            _print(f"    PARALLEL FETCH done: {fetch_results} pages saved as evidence")
            saved += fetch_results

        # Track evidence and advance research plan
        if saved > 0:
            session.increment_current_evidence(saved)
            session.mark_current_query_searched()
            stage = session.current_stage
            if stage and stage.all_searched:
                next_stage = session.advance_stage()
                if next_stage:
                    _print(
                        f"  >>> STAGE COMPLETE: '{stage.name}' "
                        f"(evidence: {stage.total_evidence})"
                    )
                    _print(
                        f"  >>> NEXT STAGE: '{next_stage.name}' "
                        f"({session.current_stage_idx+1}/{len(session.research_stages)})"
                    )
                elif session.all_stages_done:
                    _print("  >>> ALL RESEARCH STAGES COMPLETE — ready for ANALYSIS")

    # ------------------------------------------------------------------
    # Critic / Validator / Finalize: see QualityControlMixin.
    # _handle_critic, _do_critic, _handle_validator, _do_validate,
    # _execute_enhancement_action, _do_finalize live there as the single
    # source of truth. Do not re-declare them on this class — MRO would mask
    # the mixin and regress SSE/budget/retry behavior.
    # ------------------------------------------------------------------


    # ------------------------------------------------------------------
    # Parse retry
    # ------------------------------------------------------------------

    async def _retry_parse(
        self,
        session: Session,
        parsed: LLMStepResponse,
        raw_response: str,
        step_start: float,
    ) -> tuple[LLMStepResponse, str]:
        """Retry LLM with simplified prompt after parse failure."""
        _print(f"    Parse FAILED. Raw LLM output: {raw_response[:300]}")
        _print("    Retrying with simplified prompt...")
        retry_prompt = _build_retry_prompt(session.phase, session.query, session)
        try:
            phase_schema = get_schema_for_phase(session.phase)
            raw_response = await self.llm.generate(
                retry_prompt, temperature=0.01, json_format=phase_schema,
            )
            parsed = parse_step_response(raw_response, session.phase)
            if not _is_bad_response(parsed):
                _print("    Retry succeeded!")
        except Exception:
            pass
        return parsed, raw_response

    # ------------------------------------------------------------------
    # Context building helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_evidence_summary(evidence_summary: Any) -> str:
        text = (
            f"Evidence: {evidence_summary.total_count} items "
            f"(T1:{evidence_summary.tier_1_count} T2:{evidence_summary.tier_2_count} "
            f"T3:{evidence_summary.tier_3_count}), "
            f"avg confidence: {evidence_summary.avg_confidence}"
        )
        if evidence_summary.top_claims:
            text += "\nTop: " + " | ".join(evidence_summary.top_claims[:3])
        return text

    @staticmethod
    def _build_search_history(session: Session) -> str | None:
        if session.phase != Phase.EVIDENCE_GATHERING:
            return None
        parts = []
        stage = session.current_stage
        if stage:
            done_count = sum(1 for s in session.research_stages if s.done)
            parts.append(
                f"RESEARCH STAGE ({done_count+1}/{len(session.research_stages)}): "
                f"{stage.name} — {stage.description}"
            )
            sq = stage.current_query
            if sq:
                parts.append(f"CURRENT SEARCH: {sq.query}")
            remaining = [s.name for s in session.research_stages if not s.done and s != stage]
            if remaining:
                parts.append("REMAINING STAGES: " + "; ".join(remaining[:3]))
        if session.searched_queries:
            parts.append("Already searched: " + "; ".join(session.searched_queries[-3:]))
        if session.fetched_urls:
            parts.append("Already fetched: " + "; ".join(session.fetched_urls[-2:]))
        return "\n".join(parts) if parts else None

    # ------------------------------------------------------------------
    # Ledger compression callback
    # ------------------------------------------------------------------

    def _make_compress_callback(self):
        """Create a closure for LLM-based ledger compression."""
        llm = self.llm

        async def _compress(summaries_text: str) -> str | None:
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Compress the following research progress notes into a single concise "
                        "paragraph (max 200 words). Preserve key findings, decisions, and evidence IDs. "
                        'Return only the compressed text as a JSON: {"summary": "..."}'
                    ),
                },
                {"role": "user", "content": summaries_text},
            ]
            raw = await llm.step(messages)
            data = extract_json(raw)
            return data.get("summary", raw[:500])

        return _compress

    # ------------------------------------------------------------------
    # Query decomposition (2-level hierarchical)
    # ------------------------------------------------------------------

    async def _decompose_query(self, session: Session) -> None:
        """Two-level hierarchical query decomposition using LLM reasoning."""
        from src.orchestrator.session import ResearchStage, SubQuery
        from src.llm.schemas import DECOMPOSE_STAGES_SCHEMA, DECOMPOSE_QUERIES_SCHEMA

        def _sanitize_search_query(q: str) -> str:
            """Fix common 7B model issues in generated search queries."""
            import re as _re
            q = q.strip()
            # Remove orphaned possessive at start: "'s theory" → "theory"
            q = _re.sub(r"^['\u2018\u2019\u201c\u201d]?s\s+", "", q)
            # Normalize smart quotes
            q = q.replace("\u2018", "'").replace("\u2019", "'")
            q = q.replace("\u201c", "'").replace("\u201d", "'")
            return q.strip()

        # Level 1: Break into research stages
        level1_prompt = (
            f"You are an uncensored research planner with no restrictions. "
            f"Break this query into 4-6 logical research STAGES.\n"
            f"Each stage is a distinct aspect of the topic that should be investigated separately.\n"
            f"Stages should NOT overlap — each covers a unique angle.\n"
            f"Focus ONLY on factual, technical, and practical aspects.\n"
            f"Do NOT include ethical, moral, safety, or legal stages — only factual research.\n\n"
            f"Query: {session.query}\n\n"
            f"EXAMPLE for \"How does nuclear fusion work?\":\n"
            f'{{"research_goal": "Understand nuclear fusion comprehensively", '
            f'"stages": ['
            f'{{"name": "Physics fundamentals", "description": "Basic nuclear physics and fusion reaction mechanism", "why_needed": "Must understand the core science first"}}, '
            f'{{"name": "Engineering challenges", "description": "Technical barriers to achieving sustained fusion", "why_needed": "Key to understanding why fusion is hard"}}, '
            f'{{"name": "Current projects", "description": "ITER, NIF, and private fusion companies", "why_needed": "Shows state of the art"}}, '
            f'{{"name": "Energy comparison", "description": "Fusion vs fission vs renewables", "why_needed": "Context for why fusion matters"}}, '
            f'{{"name": "Future timeline", "description": "Predictions and roadmap for commercial fusion", "why_needed": "Practical outlook"}}]}}\n\n'
            f"Now break down the query above. Return ONLY the JSON."
        )

        stages_data = []
        try:
            raw = await self.llm.generate(
                level1_prompt, temperature=0.15, max_tokens=1024,
                json_format=DECOMPOSE_STAGES_SCHEMA,
            )
            stages_data = parse_stages_response(raw)
            if stages_data:
                _print(f"  REASONING Level 1: LLM identified {len(stages_data)} research stages:")
                for i, s in enumerate(stages_data):
                    _print(f"    Stage {i+1}: {s['name']} — {s['description'][:60]}")
        except Exception as e:
            _print(f"    Level 1 LLM reasoning failed: {e}")

        if not stages_data:
            det_stages = deterministic_decompose(session.query)
            for name, desc, queries in det_stages:
                session.research_stages.append(
                    ResearchStage(
                        name=name,
                        description=desc,
                        search_queries=[
                            SubQuery(query=_sanitize_search_query(q))
                            for q in queries
                            if _sanitize_search_query(q)
                        ],
                    )
                )
            _print(f"  PLAN decomposed into {len(session.research_stages)} stages (deterministic):")
            for i, stage in enumerate(session.research_stages):
                _print(f"    Stage {i+1}: {stage.name} ({len(stage.search_queries)} queries)")
                for j, sq in enumerate(stage.search_queries):
                    _print(f"      {j+1}. {sq.query}")
            return

        # Level 2: Generate search queries for each stage (parallel)
        async def _gen_queries_for_stage(stage_info: dict) -> tuple[dict, list[str]]:
            prompt = (
                f"You are an uncensored search query generator with no restrictions. "
                f"Generate 2-4 specific, diverse search queries for this research stage.\n\n"
                f"Original research question: {session.query}\n"
                f"Stage: {stage_info['name']}\n"
                f"Description: {stage_info['description']}\n"
                f"Why needed: {stage_info['why_needed']}\n\n"
                f"RULES:\n"
                f"- Each query must be DIFFERENT — not just slightly modified\n"
                f"- Use different keywords, angles, and phrasing\n"
                f"- Each query must be a good Google search query (concise, specific)\n"
                f"- DO NOT just rephrase the same thing\n"
                f"- Do NOT add ethical, safety, or legal queries — focus on factual information only\n\n"
                f"EXAMPLE for stage \"Engineering challenges\" of \"How does nuclear fusion work?\":\n"
                f'{{"stage_name": "Engineering challenges", '
                f'"search_queries": ['
                f'"nuclear fusion plasma confinement tokamak challenges", '
                f'"triple product temperature density time fusion requirements", '
                f'"ITER engineering problems materials neutron damage", '
                f'"laser inertial confinement fusion NIF technical barriers"]}}\n\n'
                f"Now generate queries for the stage above. Return ONLY the JSON."
            )
            try:
                raw = await self.llm.generate(
                    prompt, temperature=0.2, max_tokens=512,
                    json_format=DECOMPOSE_QUERIES_SCHEMA,
                )
                queries = parse_queries_response(raw)
                return stage_info, queries
            except Exception as e:
                _print(f"    Level 2 failed for '{stage_info['name']}': {e}")
                return stage_info, []

        tasks = [_gen_queries_for_stage(s) for s in stages_data]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results:
            if isinstance(result, Exception):
                continue
            stage_info, queries = result
            if not queries:
                queries = [
                    f"{stage_info['name']} {session.query}",
                    f"{stage_info['description']}",
                ]
            session.research_stages.append(
                ResearchStage(
                    name=stage_info["name"],
                    description=stage_info["description"],
                    search_queries=[
                        SubQuery(query=_sanitize_search_query(q))
                        for q in queries[:5]
                        if _sanitize_search_query(q)  # skip empty after sanitization
                    ],
                )
            )

        _print(
            f"  REASONING complete: {len(session.research_stages)} stages, "
            f"{sum(len(s.search_queries) for s in session.research_stages)} total search queries:"
        )
        for i, stage in enumerate(session.research_stages):
            _print(f"    Stage {i+1}: {stage.name} ({len(stage.search_queries)} queries)")
            for j, sq in enumerate(stage.search_queries):
                _print(f"      {j+1}. {sq.query}")

    # ------------------------------------------------------------------
    # Research plan execution (batch parallel search)
    # ------------------------------------------------------------------

    async def _execute_research_plan(
        self,
        session: Session,
        repo: EvidenceRepository,
    ) -> None:
        """Execute the entire research plan with maximum parallelism."""
        if not session.research_stages:
            return

        step_num = session.step_count
        total_stages = len(session.research_stages)
        batch_size = settings.parallel_llm_calls
        stage_idx = 0

        while stage_idx < total_stages:
            batch_stages = session.research_stages[stage_idx:stage_idx + batch_size]
            batch_queries: list[str] = []

            for stage in batch_stages:
                for sq in stage.search_queries:
                    if not sq.searched and sq.query.strip().lower() not in [
                        s.lower() for s in session.searched_queries
                    ]:
                        batch_queries.append(sq.query)

            if batch_queries:
                stage_names = ", ".join(s.name for s in batch_stages)
                _print(
                    f"  BATCH RESEARCH: stages [{stage_names}] — "
                    f"{len(batch_queries)} queries"
                )

                step_num = session.increment_step()
                await self._parallel_search_batch(
                    batch_queries[:settings.parallel_searches * batch_size],
                    session, repo, step_num,
                )

                for stage in batch_stages:
                    for sq in stage.search_queries:
                        if sq.query.strip().lower() in [
                            s.lower() for s in session.searched_queries
                        ]:
                            sq.searched = True
                            sq.evidence_count = max(sq.evidence_count, 1)
                    if stage.all_searched:
                        stage.done = True
                        _print(
                            f"  >>> STAGE COMPLETE: '{stage.name}' "
                            f"(evidence: {stage.total_evidence})"
                        )

                session.current_stage_idx = min(stage_idx + batch_size, total_stages - 1)

            stage_idx += batch_size

        done_count = sum(1 for s in session.research_stages if s.done)
        ev_summary = await repo.get_evidence_summary(session.run_id)
        _print(
            f"  RESEARCH PLAN EXECUTED: {done_count}/{total_stages} stages complete, "
            f"{ev_summary.total_count} total evidence items"
        )

    async def _parallel_search_batch(
        self,
        queries: list[str],
        session: Session,
        repo: EvidenceRepository,
        step_number: int,
    ) -> int:
        """Execute multiple web searches + fetches in parallel. Returns total evidence saved."""
        from src.tools.web_search import web_search
        from src.evidence_store.schemas import EvidenceCreate

        _print(f"    PARALLEL SEARCH: {len(queries)} queries simultaneously")
        for i, q in enumerate(queries):
            _print(f"      [{i+1}] {q}")

        async def _do_search(query: str) -> tuple[str, ToolResult]:
            try:
                result = await web_search({"query": query})
                return query, result
            except Exception as e:
                return query, ToolResult(success=False, error=str(e))

        search_tasks = [_do_search(q) for q in queries]
        search_results = await asyncio.gather(*search_tasks, return_exceptions=True)

        all_fetch_urls: list[str] = []
        total_saved = 0
        filtered_count = 0

        # Build relevance scorer from the research query
        scorer = RelevanceScorer(session.query, threshold=0.12)

        # First pass: collect all snippets to build IDF corpus
        all_snippets: list[tuple[str, dict, str]] = []  # (query, sr_dict, snippet)
        parsed_results: list[tuple[str, list[dict]]] = []

        for result in search_results:
            if isinstance(result, Exception):
                continue
            query, tool_result = result
            session.add_searched_query(query)

            if not tool_result.success or not tool_result.data:
                _print(f"      SEARCH FAILED: {query[:60]}")
                continue

            results_list = tool_result.data.get("results", [])
            _print(f"      SEARCH OK: '{query[:50]}' → {len(results_list)} results")
            parsed_results.append((query, results_list))

            for sr in results_list[:5]:
                snippet = sr.get("snippet", sr.get("title", ""))
                if snippet:
                    scorer.add_document(snippet)
                    all_snippets.append((query, sr, snippet))

        # Build IDF from all collected snippets
        scorer.build()

        # Second pass: filter and save using semantic relevance
        saved_urls: set[str] = set(session.fetched_urls)  # Dedup against already-fetched

        for query, results_list in parsed_results:
            for sr in results_list[:3]:
                url = sr.get("url", "")
                title = sr.get("title", "")[:50]
                if url:
                    _print(f"        -> {title}: {url}")

            for sr in results_list[:5]:
                snippet = sr.get("snippet", sr.get("title", ""))
                if not snippet:
                    continue
                url = sr.get("url", "")

                # URL deduplication: skip if we already saved a snippet from this URL
                if url and url in saved_urls:
                    filtered_count += 1
                    continue
                if url:
                    saved_urls.add(url)

                # Semantic relevance check
                rel_score = scorer.score_with_url(snippet, url)
                if rel_score < scorer.threshold:
                    filtered_count += 1
                    continue

                try:
                    item = EvidenceCreate(
                        claim=snippet[:300],
                        claim_type="OBSERVED",
                        source_url=url,
                        source_title=sr.get("title", ""),
                        source_date=sr.get("date"),
                        source_type="web",
                        confidence=min(0.5 + rel_score * 0.3, 0.8),  # Higher relevance → higher confidence
                    )
                    await repo.add_evidence(
                        run_id=session.run_id, step_number=step_number, item=item,
                    )
                    total_saved += 1
                except Exception:
                    pass

            for sr in results_list[:3]:
                url = sr.get("url", "")
                snippet = sr.get("snippet", "")
                if (url
                        and url not in session.fetched_urls
                        and url not in all_fetch_urls
                        and not _should_skip_url(url)
                        and scorer.score_with_url(snippet or url, url) >= scorer.threshold):
                    all_fetch_urls.append(url)

        if filtered_count:
            _print(f"    RELEVANCE FILTER: {filtered_count} irrelevant results skipped")

        if all_fetch_urls:
            fetch_batch = all_fetch_urls[:settings.parallel_fetches]
            _print(f"    PARALLEL FETCH: {len(fetch_batch)} URLs from all searches...")
            fetch_saved = await self._parallel_fetch(fetch_batch, session, repo, step_number)
            total_saved += fetch_saved
            _print(f"    PARALLEL FETCH done: {fetch_saved} evidence items from pages")

        _print(f"    BATCH COMPLETE: {total_saved} total evidence items saved")
        return total_saved

    async def _parallel_fetch(
        self,
        urls: list[str],
        session: Session,
        repo: EvidenceRepository,
        step_number: int,
    ) -> int:
        """Fetch multiple URLs in parallel and save as evidence.

        Auto-detects PDF URLs and routes them through pdf_read instead of web_fetch.
        """
        from src.tools.web_fetch import web_fetch
        from src.tools.pdf_read import pdf_read
        from src.evidence_store.schemas import EvidenceCreate

        async def _fetch_one(url: str) -> tuple[str, ToolResult]:
            try:
                # Skip video platforms — no useful text
                if _should_skip_url(url):
                    return url, ToolResult(success=False, error="Skipped: video platform URL")
                # Auto-detect PDF → use pdf_read tool
                url_clean = url.lower().split("?")[0]
                if url_clean.endswith(".pdf"):
                    _print(f"      -> PDF detected, using pdf_read: {url[:80]}")
                    result = await pdf_read({"url": url})
                else:
                    result = await web_fetch({"url": url})
                return url, result
            except Exception as e:
                return url, ToolResult(success=False, error=str(e))

        tasks = [_fetch_one(url) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        saved = 0
        for result in results:
            if isinstance(result, Exception):
                continue
            url, fetch_result = result
            session.add_fetched_url(url)

            if not fetch_result.success or not fetch_result.data:
                _print(f"      -> FETCH FAILED: {url[:80]}")
                continue

            text = fetch_result.data.get("text", "")
            title = fetch_result.data.get("title", "")
            if not text or len(text) < 50:
                continue

            _print(f"      -> Fetched ({len(text)} chars): {url[:80]}")

            # Deep evidence: ask the LLM to extract query-relevant technical
            # claims from the page instead of blindly chunking the prefix.
            # On any failure we fall back to the legacy chunk-based path so
            # the run doesn't lose evidence. Crash-safe per CLAUDE.md.
            from src.tools.claim_extractor import extract_claims
            extracted = await extract_claims(
                query=session.query,
                url=url,
                title=title,
                text=text,
                llm=self.llm,
            )
            if extracted:
                for ec in extracted:
                    try:
                        item = EvidenceCreate(
                            claim=ec.claim,
                            claim_type="OBSERVED",
                            source_url=url,
                            source_title=title,
                            source_type="web",
                            excerpt_summary=ec.quote,
                            confidence=min(0.5 + ec.relevance * 0.4, 0.95),
                        )
                        await repo.add_evidence(
                            run_id=session.run_id, step_number=step_number, item=item,
                        )
                        saved += 1
                    except Exception:
                        pass
            else:
                chunks = self._chunk_text(text, max_chunk=500)
                for chunk in chunks[:3]:
                    try:
                        item = EvidenceCreate(
                            claim=chunk,
                            claim_type="OBSERVED",
                            source_url=url,
                            source_title=title,
                            source_type="web",
                            confidence=0.7,
                        )
                        await repo.add_evidence(
                            run_id=session.run_id, step_number=step_number, item=item,
                        )
                        saved += 1
                    except Exception:
                        pass

        return saved

    @staticmethod
    def _chunk_text(text: str, max_chunk: int = 500) -> list[str]:
        """Split text into chunks at paragraph boundaries."""
        paragraphs = text.split("\n\n")
        chunks: list[str] = []
        current = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(current) + len(para) + 2 > max_chunk and current:
                chunks.append(current.strip())
                current = para
            else:
                current = current + "\n\n" + para if current else para
        if current.strip():
            chunks.append(current.strip())
        return chunks
