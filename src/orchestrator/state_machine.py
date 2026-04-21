"""Phase enum, transition table, and guard conditions for the research state machine."""

from __future__ import annotations

from src.llm.response_parser import Phase
from src.logging_.logger import get_logger

logger = get_logger(__name__)

# Valid transitions: from_phase -> set of allowed to_phases
# Relaxed for 7B models — allow skipping intermediate phases
TRANSITIONS: dict[Phase, set[Phase]] = {
    Phase.INTAKE: {Phase.PLAN, Phase.EVIDENCE_GATHERING},
    Phase.PLAN: {Phase.EVIDENCE_GATHERING},
    Phase.EVIDENCE_GATHERING: {Phase.ANALYSIS, Phase.SYNTHESIZE, Phase.VERIFY, Phase.FINALIZE},
    Phase.ANALYSIS: {Phase.VERIFY, Phase.SYNTHESIZE, Phase.CRITIC, Phase.FINALIZE, Phase.EVIDENCE_GATHERING},
    Phase.VERIFY: {Phase.EVIDENCE_GATHERING, Phase.SYNTHESIZE, Phase.CRITIC, Phase.FINALIZE},
    Phase.SYNTHESIZE: {Phase.CRITIC, Phase.FINALIZE},
    Phase.CRITIC: {Phase.EVIDENCE_GATHERING, Phase.VALIDATE, Phase.FINALIZE},
    Phase.VALIDATE: {Phase.EVIDENCE_GATHERING, Phase.FINALIZE},
    Phase.FINALIZE: set(),  # Terminal
    Phase.TIMEOUT_FINALIZE: set(),  # Terminal
}

# Any phase can go to TIMEOUT_FINALIZE (handled separately)
TERMINAL_PHASES = {Phase.FINALIZE, Phase.TIMEOUT_FINALIZE}


def is_valid_transition(from_phase: Phase, to_phase: Phase) -> bool:
    """Check if a phase transition is allowed."""
    if to_phase == Phase.TIMEOUT_FINALIZE:
        return True  # Always allowed (deadline override)
    return to_phase in TRANSITIONS.get(from_phase, set())


def validate_transition(
    current_phase: Phase,
    requested_phase: Phase | None,
    has_candidate_answer: bool = False,
    has_evidence: bool = False,
) -> Phase:
    """Validate and potentially override a phase transition.

    The orchestrator controls transitions — the LLM can suggest, but guards decide.

    Returns the approved next phase.
    """
    if requested_phase is None:
        return current_phase  # No transition requested

    # Check basic validity
    if not is_valid_transition(current_phase, requested_phase):
        logger.warning(
            "invalid_transition_blocked",
            from_phase=current_phase.value,
            requested=requested_phase.value,
        )
        # Instead of blocking, try to find a reasonable forward path
        if requested_phase == Phase.FINALIZE and has_evidence:
            logger.info("transition_redirect", to="SYNTHESIZE")
            return Phase.SYNTHESIZE
        return current_phase

    # Guard: ANALYSIS requires evidence to exist
    if requested_phase == Phase.ANALYSIS and not has_evidence:
        logger.warning("guard_blocked", reason="ANALYSIS requires evidence")
        return Phase.EVIDENCE_GATHERING

    logger.info(
        "phase_transition",
        from_phase=current_phase.value,
        to_phase=requested_phase.value,
    )
    return requested_phase


def is_terminal(phase: Phase) -> bool:
    """Check if a phase is terminal (no further transitions)."""
    return phase in TERMINAL_PHASES
