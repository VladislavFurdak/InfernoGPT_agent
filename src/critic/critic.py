"""Adversarial critic pass — structured JSON request/response protocol.

Request: JSON object with query, candidate_answer, evidence items
Response: JSON object with passed, score, issues (with search_queries), summary
"""

from __future__ import annotations

import json
from typing import Any, Callable, Coroutine

from config.settings import settings
from src.evidence_store.schemas import EvidenceItem
from src.llm.client import LLMClient
from src.llm.prompts import CRITIC_PROMPT
from src.llm.response_parser import CriticResult, parse_critic_result
from src.llm.schemas import CRITIC_SCHEMA
from src.logging_.logger import get_logger

logger = get_logger(__name__)

_EXPECTED_CRITIC_TOKENS = 500

OnProgress = Callable[[int, str], Coroutine[Any, Any, None]] | None


def _build_critic_request(
    query: str,
    candidate_answer: str,
    evidence: list[EvidenceItem],
) -> str:
    """Build structured JSON request for the critic.

    The critic receives a machine-readable JSON object, not free-form text.
    This ensures consistent input format regardless of query content.
    """
    evidence_items = []
    for ev in evidence:
        item: dict[str, Any] = {
            "id": ev.id,
            "claim": ev.claim[:200],
            "claim_type": ev.claim_type,
            "quality_tier": ev.quality_tier,
            "confidence": ev.confidence,
        }
        if ev.source_url:
            item["source_url"] = ev.source_url
        if ev.source_title:
            item["source_title"] = ev.source_title
        evidence_items.append(item)

    request_obj = {
        "query": query,
        "candidate_answer": candidate_answer,
        "evidence_count": len(evidence_items),
        "evidence_items": evidence_items,
    }

    return json.dumps(request_obj, ensure_ascii=False, indent=2)


async def run_critic(
    llm: LLMClient,
    query: str,
    candidate_answer: str,
    evidence: list[EvidenceItem],
    on_progress: OnProgress = None,
) -> CriticResult:
    """Run adversarial review using structured JSON protocol.

    Request format (JSON):
        {
            "query": "original user query",
            "candidate_answer": "the answer to review",
            "evidence_count": 36,
            "evidence_items": [
                {"id": "ev_001", "claim": "...", "source_url": "...", ...}
            ]
        }

    Response format (JSON):
        {
            "passed": false,
            "score": 0.4,
            "issues": [
                {
                    "severity": "major",
                    "category": "missing_topic",
                    "description": "Query asks about GPS but answer ignores it",
                    "search_queries": ["GPS relativity correction"],
                    "affected_claims": []
                }
            ],
            "summary": "Answer misses GPS applications."
        }
    """
    request_json = _build_critic_request(query, candidate_answer, evidence)

    prompt = (
        f"{CRITIC_PROMPT}\n\n"
        f"REQUEST (JSON):\n{request_json}\n\n"
        f"Analyze the candidate_answer against the query and evidence.\n"
        f"Return your review as JSON:"
    )

    try:
        if on_progress:
            await on_progress(0, "Starting critic review...")

        model = settings.llm_model_critic
        tokens_received = 0
        collected: list[str] = []

        stream = await llm.generate_stream(
            prompt,
            model=model,
            temperature=settings.llm_critic_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        async for token in stream:
            collected.append(token)
            tokens_received += 1

            if on_progress and tokens_received % 10 == 0:
                pct = min(95, int(tokens_received / _EXPECTED_CRITIC_TOKENS * 100))
                await on_progress(pct, f"Reviewing... ({tokens_received} tokens)")

        raw = "".join(collected)

        if on_progress:
            await on_progress(100, "Critic review complete.")

        result = parse_critic_result(raw)

        logger.info(
            "critic_completed",
            verdict=result.verdict,
            score=result.overall_score_100,
            major_issues=len(result.major_issues),
            fixes=len(result.fixes),
            scores=result.scores.model_dump() if result.scores else {},
            tokens=tokens_received,
        )
        return result

    except Exception as e:
        logger.error("critic_failed", error=str(e))
        if on_progress:
            await on_progress(100, f"Critic failed: {e}")
        return CriticResult(
            verdict="fail",
            overall_score_100=0,
            major_issues=[f"Critic pass failed with error: {e}"],
            fixes=["Re-run critic pass"],
        )
