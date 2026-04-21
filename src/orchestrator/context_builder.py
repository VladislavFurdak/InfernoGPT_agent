"""Context builder mixin — evidence summary formatting, search history, compression."""

from __future__ import annotations

from typing import Any

from config.settings import settings
from src.evidence_store.schemas import EvidenceSummary
from src.llm.client import LLMClient
from src.llm.response_parser import LLMStepResponse, Phase
from src.logging_.logger import get_logger
from src.orchestrator.session import Session

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Module-level helpers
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


class ContextBuilderMixin:
    """Methods for building context messages, formatting evidence, and ledger compression."""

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

