"""Quality control mixin — critic, validator, and auto-enhancement.

Source of truth for:
- CRITIC phase (gated by ``Session.critic_enabled``, off by default)
- VALIDATE phase (completeness check + bounded enhancement actions)
- Evidence-gated FINALIZE dispatch

``ResearchRunner`` composes this mixin; ``QualityControlMixin`` methods must
not be redefined on the runner class or the MRO will mask this file.
"""

from __future__ import annotations

from config.settings import settings
from src.critic.critic import run_critic
from src.evidence_store.repository import EvidenceRepository
from src.finalizer import finalize
from src.llm.response_parser import FinalAnswer, Phase
from src.logging_.logger import get_logger
from src.orchestrator.budget import BudgetManager
from src.orchestrator.context_builder import _print
from src.orchestrator.session import Session
from src.scratchpad.ledger import Ledger

logger = get_logger(__name__)


class QualityControlMixin:
    """Methods for critic passes, completeness validation, and auto-enhancement."""

    async def _handle_critic(
        self,
        session: Session,
        ledger: Ledger,
        budget: BudgetManager,
        repo: EvidenceRepository,
    ) -> None:
        """Run the critic pass (if enabled) and decide next phase.

        Gated by ``session.critic_enabled`` (off by default). When disabled
        the phase is a no-op pass-through to VALIDATE — this prevents small
        local models (which return placeholder JSON score=0/100) from looping
        CRITIC → EVIDENCE_GATHERING forever. Enable per-run via CLI
        ``/critic on`` or API ``critic_enabled=true`` with a capable model.

        When enabled, cycles are capped by ``settings.critic_max_iterations``.
        On rejection: extracts search_queries from issues and stores them in
        ``session.critic_search_queries`` so the next EVIDENCE_GATHERING round
        does targeted searches instead of generic ones.
        """
        if not session.critic_enabled:
            _print("  CRITIC SKIPPED (disabled by default) — moving to VALIDATE")
            session.phase = Phase.VALIDATE
            return

        if session.critic_iterations >= settings.critic_max_iterations:
            _print(
                f"  CRITIC budget spent "
                f"({session.critic_iterations}/{settings.critic_max_iterations}) "
                f"— moving to VALIDATE"
            )
            session.phase = Phase.VALIDATE
            return
        session.critic_iterations += 1

        _print(f"  Running CRITIC pass (iter {session.critic_iterations}"
               f"/{settings.critic_max_iterations})...")

        # Budget guard — skip critic if deadline is close
        budget_status = budget.check()
        if budget_status.should_finalize:
            _print("  CRITIC skipped — deadline reached, forcing TIMEOUT_FINALIZE")
            session.phase = Phase.TIMEOUT_FINALIZE
            return
        if budget_status.fraction_remaining < 0.15:
            _print(f"  CRITIC skipped — low budget ({budget_status.fraction_remaining:.0%}), "
                   f"moving to VALIDATE")
            session.phase = Phase.VALIDATE
            return

        if self.on_step:
            await self.on_step({
                "type": "phase",
                "phase": "CRITIC",
                "status": "started",
                "message": "Running adversarial review of collected evidence...",
            })

        result = await self._do_critic(session, ledger, budget, repo)

        # Post-critic budget check — critic call itself may have consumed remaining budget
        budget_status = budget.check()
        if budget_status.should_finalize:
            _print("  CRITIC completed but deadline reached — forcing TIMEOUT_FINALIZE")
            session.phase = Phase.TIMEOUT_FINALIZE
            return

        verdict = result.verdict
        score = result.overall_score_100
        scores = result.scores

        _print(f"  CRITIC verdict={verdict} score={score}/100 "
               f"[cov={scores.coverage} calc={scores.calculations} "
               f"depth={scores.depth} ex={scores.examples} src={scores.sources}]")

        if result.passed:
            # verdict = "pass" or "weak_pass"
            session.critic_search_queries = []
            session.critic_issues_summary = ""
            if self.on_step:
                await self.on_step({
                    "type": "phase",
                    "phase": "CRITIC",
                    "status": "passed",
                    "verdict": verdict,
                    "score": score,
                    "scores": scores.model_dump(),
                    "message": f"Critic {verdict} (score={score}/100)",
                })
            session.phase = Phase.VALIDATE
        else:
            # verdict = "revise" or "fail" — extract fixes as search guidance
            for issue in result.major_issues:
                _print(f"    MAJOR: {issue}")
            for fix in result.fixes:
                _print(f"    FIX: {fix}")

            # Store fixes and missing elements in session for targeted EVIDENCE_GATHERING
            session.critic_search_queries = result.fixes[:6]
            session.critic_issues_summary = "; ".join(result.major_issues[:3])

            retries = session.increment_retry("critic")
            budget_status = budget.check()
            low_budget = budget_status.fraction_remaining < 0.20

            if retries >= settings.max_retries_per_branch or low_budget:
                reason = "retries exhausted" if retries >= settings.max_retries_per_branch else "low budget (<20%)"
                _print(f"  CRITIC {reason} ({retries} retries, {budget_status.fraction_remaining:.0%} budget) — moving to VALIDATE")
                if self.on_step:
                    await self.on_step({
                        "type": "phase",
                        "phase": "CRITIC",
                        "status": "retries_exhausted",
                        "verdict": verdict,
                        "score": score,
                        "scores": scores.model_dump(),
                        "major_issues": result.major_issues[:3],
                        "message": f"Critic {verdict} (score={score}/100), retries exhausted",
                    })
                session.phase = Phase.VALIDATE
            else:
                _print(f"  CRITIC {verdict} (score={score}/100) — "
                       f"targeted evidence gathering (retry {retries}, "
                       f"{len(result.fixes)} fixes)")
                if self.on_step:
                    await self.on_step({
                        "type": "phase",
                        "phase": "CRITIC",
                        "status": "rejected",
                        "verdict": verdict,
                        "score": score,
                        "scores": scores.model_dump(),
                        "retry": retries,
                        "major_issues": result.major_issues[:3],
                        "fixes": result.fixes[:4],
                        "missing_elements": result.missing_elements[:4],
                        "message": f"Critic {verdict} (score={score}/100): "
                                   f"{'; '.join(result.major_issues[:2])}",
                    })
                session.phase = Phase.EVIDENCE_GATHERING

    async def _do_critic(
        self,
        session: Session,
        ledger: Ledger,
        budget: BudgetManager,
        repo: EvidenceRepository,
    ) -> CriticResult:
        """Run the critic pass. Returns full CriticResult (not just bool)."""
        evidence = await repo.get_evidence_for_run(session.run_id)

        if self.on_step:
            await self.on_step({
                "type": "phase",
                "phase": "CRITIC",
                "status": "reviewing",
                "evidence_count": len(evidence),
                "message": f"Reviewing {len(evidence)} evidence items against the answer...",
            })

        async def _critic_progress(pct: int, message: str) -> None:
            _print(f"    CRITIC progress: {pct}% — {message}")
            if self.on_step:
                await self.on_step({
                    "type": "phase",
                    "phase": "CRITIC",
                    "status": "progress",
                    "progress_pct": pct,
                    "message": message,
                })

        result = await run_critic(
            self.llm,
            query=session.query,
            candidate_answer=session.candidate_answer or "",
            evidence=evidence,
            on_progress=_critic_progress,
        )

        step_num = session.increment_step()
        scores = result.scores
        await repo.log_step(
            run_id=session.run_id,
            step_number=step_num,
            phase="CRITIC",
            reasoning_summary=(
                f"verdict={result.verdict} score={result.overall_score_100}/100 "
                f"[cov={scores.coverage} calc={scores.calculations} depth={scores.depth} "
                f"ex={scores.examples} src={scores.sources}] "
                f"major={len(result.major_issues)} fixes={len(result.fixes)} "
                f"issues={'; '.join(result.major_issues[:2])}"
            ),
        )

        return result

    # ------------------------------------------------------------------
    # Finalize
    # ------------------------------------------------------------------

    async def _do_finalize(
        self,
        session: Session,
        ledger: Ledger,
        budget: BudgetManager,
        repo: EvidenceRepository,
    ) -> FinalAnswer:
        """Run the finalizer and return the final answer.

        Note: auto-calculations and diagrams are now handled by the VALIDATE phase.
        _do_finalize only assembles the final answer from collected evidence.
        """
        evidence = await repo.get_evidence_for_run(session.run_id)
        time_pressure = session.phase == Phase.TIMEOUT_FINALIZE

        # Update current_phase in DB so the frontend shows "Finalizing..."
        finalize_phase = "TIMEOUT_FINALIZE" if time_pressure else "FINALIZE"
        await repo.update_run(session.run_id, current_phase=finalize_phase)
        _print(f"  Finalizing with {len(evidence)} evidence items (time_pressure={time_pressure})")

        # Fallback: if no evidence collected, generate answer from LLM knowledge
        if not evidence:
            logger.warning("finalize_no_evidence_fallback", query=session.query[:80])
            _print("  WARNING: No evidence collected — generating answer from LLM knowledge")
            try:
                fallback_prompt = (
                    f"You are a knowledgeable research assistant. The web search failed to find "
                    f"relevant evidence, but you should still provide a comprehensive answer "
                    f"based on your training knowledge.\n\n"
                    f"Query: {session.query}\n\n"
                    f"Write a detailed, well-structured Markdown report answering this query. "
                    f"REQUIREMENTS:\n"
                    f"- At least 3000 characters\n"
                    f"- Use ## headers, ### subsections, **bold**, bullet lists, tables\n"
                    f"- Be thorough and cover all aspects of the query\n"
                    f"- Include specific facts, dates, names, numbers where possible\n"
                    f"- Write ONLY the Markdown report text. No JSON wrapping."
                )
                raw = await self.llm.generate(
                    fallback_prompt,
                    temperature=0.3,
                    max_tokens=settings.finalize_max_tokens,
                    num_ctx=settings.finalize_num_ctx,
                    json_format=False,
                )
                answer_text = raw.strip()
                if len(answer_text) < 200:
                    raise ValueError(f"Fallback answer too short: {len(answer_text)} chars")
                _print(f"  Fallback answer generated: {len(answer_text)} chars")
                return FinalAnswer(
                    answer_text=answer_text,
                    claims=[],
                    overall_confidence=0.3,
                    caveats=[
                        "This answer was generated from LLM knowledge without web evidence. "
                        "Facts may not be up-to-date. Verify important claims independently."
                    ],
                )
            except Exception as e:
                logger.error("finalize_fallback_failed", error=str(e))
                _print(f"  Fallback also failed: {e}")
                return FinalAnswer(
                    answer_text=(
                        f"Unable to find sufficient evidence to answer: {session.query}\n\n"
                        f"The research agent could not gather relevant information for this query. "
                        f"Please try rephrasing or providing more context."
                    ),
                    claims=[],
                    overall_confidence=0.0,
                    caveats=["No evidence was collected and fallback generation failed."],
                )

        return await finalize(
            self.llm,
            query=session.query,
            evidence=evidence,
            ledger_summaries=ledger.get_recent_summaries(5),
            time_pressure=time_pressure,
            repo=repo,
            intent=session.intent,
            user_brief=session.user_brief,
        )

    # ------------------------------------------------------------------
    # Completeness Validator
    # ------------------------------------------------------------------

    async def _handle_validator(
        self,
        session: Session,
        ledger: Ledger,
        budget: BudgetManager,
        repo: EvidenceRepository,
    ) -> None:
        """Run the completeness validator and execute enhancement actions."""
        validation_iteration = session.retry_counts.get("validation", 0)
        max_iterations = settings.max_validation_iterations

        _print(f"  Running VALIDATE pass (iteration {validation_iteration + 1}/{max_iterations})...")

        evidence = await repo.get_evidence_for_run(session.run_id)
        result = await self._do_validate(session, evidence)

        # Log step
        step_num = session.increment_step()

        # SSE event
        if self.on_step:
            await self.on_step({
                "type": "validate",
                "iteration": validation_iteration + 1,
                "complete": result.research_complete,
                "score": result.completeness_score,
                "missing": result.missing_aspects[:5],
                "actions": len(result.enhancement_actions),
            })

        _print(
            f"    score={result.completeness_score:.2f} "
            f"complete={result.research_complete} "
            f"missing={len(result.missing_aspects)} "
            f"actions={len(result.enhancement_actions)}"
        )

        if result.research_complete or validation_iteration >= max_iterations:
            if not result.research_complete:
                _print(f"  VALIDATE: iterations exhausted ({max_iterations}) — accepting answer")
            else:
                _print(f"  VALIDATE PASSED (score={result.completeness_score:.2f}) — moving to FINALIZE")
            session.phase = Phase.FINALIZE
            return

        # Execute enhancement actions (track failures)
        actions = result.enhancement_actions[:3]  # Hard cap at 3
        _print(f"  VALIDATE: executing {len(actions)} enhancement actions")
        enhancement_failures = 0
        for action in actions:
            try:
                await self._execute_enhancement_action(action, session, repo)
            except Exception as e:
                enhancement_failures += 1
                logger.warning("enhancement_action_exception", tool=action.tool_name, error=str(e))

        if enhancement_failures == len(actions) and actions:
            _print(f"  VALIDATE: all {enhancement_failures} enhancement actions failed — forcing FINALIZE")
            session.phase = Phase.FINALIZE
            return

        # Check budget before looping
        budget_status = budget.check()
        if budget_status.should_finalize:
            _print("  VALIDATE: budget exhausted — forcing FINALIZE")
            session.phase = Phase.FINALIZE
            return

        # Loop: increment iteration counter, stay in VALIDATE for re-assessment
        session.retry_counts["validation"] = validation_iteration + 1

    async def _do_validate(
        self,
        session: Session,
        evidence: list,
    ) -> "ValidatorResult":
        """Run the LLM-based completeness assessment."""
        from src.llm.prompts import get_system_prompt
        from src.llm.response_parser import ValidatorResult, parse_validator_result
        from src.llm.schemas import VALIDATOR_SCHEMA

        # Build evidence summary for the validator
        evidence_text = "## Evidence Items\n"
        for ev in evidence[:30]:
            conf_str = f"conf={ev.confidence:.2f}" if hasattr(ev, "confidence") else ""
            src_str = f" src={ev.source_url}" if ev.source_url else ""
            evidence_text += f"- [{ev.id}] ({conf_str}{src_str}) {ev.claim[:300]}\n"

        user_content = (
            f"## Original Query\n{session.query}\n\n"
            f"## Candidate Answer\n{session.candidate_answer or '(no candidate answer yet)'}\n\n"
            f"{evidence_text}\n\n"
            f"## Research Stats\n"
            f"- Evidence items: {len(evidence)}\n"
            f"- Steps taken: {session.step_count}\n"
            f"- Searches performed: {len(session.searched_queries)}\n"
            f"- Pages fetched: {len(session.fetched_urls)}\n"
        )

        messages = [
            {"role": "system", "content": get_system_prompt(Phase.VALIDATE)},
            {"role": "user", "content": user_content},
        ]

        try:
            raw = await self.llm.step(messages, schema=VALIDATOR_SCHEMA)
            return parse_validator_result(raw)
        except Exception as e:
            logger.error("validator_failed", error=str(e))
            # Conservative: pass through to finalize
            return ValidatorResult(research_complete=True, completeness_score=0.5)

    async def _execute_enhancement_action(
        self,
        action: "EnhancementAction",
        session: Session,
        repo: EvidenceRepository,
    ) -> None:
        """Execute a single enhancement action from the validator."""
        tool_name = action.tool_name
        arguments = action.arguments
        reason = action.reason

        # Validate tool is allowed in VALIDATE phase
        allowed_tools = {"python_exec", "diagram_gen", "web_search", "web_fetch"}
        if tool_name not in allowed_tools:
            logger.warning("enhancement_tool_rejected", tool=tool_name, reason="not in VALIDATE allowlist")
            _print(f"    ENHANCE [{tool_name}]: REJECTED — not allowed in VALIDATE phase")
            return

        _print(f"    ENHANCE [{tool_name}]: {reason[:80]}")

        try:
            result = await self.tools.execute(
                tool_name, arguments,
                phase=Phase.VALIDATE,
                repo=repo, run_id=session.run_id,
                step_number=session.step_count,
            )

            if result.success and result.data:
                if tool_name == "python_exec":
                    stdout = result.data.get("stdout", "")
                    if stdout and len(stdout) > 10:
                        from src.evidence_store.schemas import EvidenceCreate
                        item = EvidenceCreate(
                            claim=f"Computation ({reason[:100]}): {stdout[:600]}",
                            source_url="python_exec:validator_enhancement",
                            source_title=reason[:100],
                            source_type="computation",
                            confidence=0.85,
                        )
                        step_num = session.increment_step()
                        await repo.add_evidence(
                            run_id=session.run_id, step_number=step_num, item=item,
                        )
                        _print(f"    ENHANCE: computation saved ({len(stdout)} chars)")

                elif tool_name == "web_search" and result.data.get("results"):
                    await self._auto_save_search_evidence(
                        result.data["results"], session, repo, session.step_count,
                    )
                    _print(f"    ENHANCE: search results saved")

                elif tool_name == "web_fetch":
                    url = arguments.get("url", "")
                    if url:
                        session.add_fetched_url(url)
                    _print(f"    ENHANCE: page fetched")

                elif tool_name == "diagram_gen":
                    _print(f"    ENHANCE: diagram generated")

            else:
                err = result.error if hasattr(result, "error") else "unknown"
                _print(f"    ENHANCE: {tool_name} failed — {err}")

        except Exception as e:
            _print(f"    ENHANCE: {tool_name} error — {e}")
            logger.warning("enhancement_action_failed", tool=tool_name, error=str(e))

