"""Chunked finalization strategy.

Groups evidence into semantic clusters by source domain, generates
partial answers per cluster, then merges into final answer.
Used when evidence items exceed the chunk threshold.
"""

from __future__ import annotations

import re
from collections import defaultdict

from config.settings import settings
from src.evidence_store.schemas import EvidenceItem
from src.llm.client import LLMClient
from src.llm.response_parser import FinalAnswer, FinalClaim, parse_final_answer
from src.llm.schemas import FINAL_ANSWER_SCHEMA
from src.logging_.logger import get_logger
from src.finalizer.common import build_general_prompt, build_technical_prompt

logger = get_logger(__name__)


def cluster_evidence(
    evidence_lines: list[str], items: list[EvidenceItem],
) -> list[list[tuple[str, EvidenceItem]]]:
    """Group evidence lines into semantic clusters by source domain/topic.

    Returns list of clusters, where each cluster is a list of (line, EvidenceItem) pairs.
    Each cluster stays within ~6000 chars to fit comfortably in a single LLM call.
    """
    MAX_CLUSTER_CHARS = 6000

    # Group by domain
    domain_groups: dict[str, list[tuple[str, EvidenceItem]]] = defaultdict(list)
    for line, ev in zip(evidence_lines, items):
        domain = "unknown"
        if ev.source_url:
            match = re.search(r"https?://(?:www\.)?([^/]+)", ev.source_url)
            if match:
                domain = match.group(1)
                parts = domain.split(".")
                if len(parts) > 2:
                    domain = ".".join(parts[-2:])
        domain_groups[domain].append((line, ev))

    # Build clusters — merge small domain groups, split large ones
    clusters: list[list[tuple[str, EvidenceItem]]] = []
    current_cluster: list[tuple[str, EvidenceItem]] = []
    current_chars = 0

    for domain in sorted(domain_groups.keys()):
        for line, ev in domain_groups[domain]:
            if current_chars + len(line) > MAX_CLUSTER_CHARS and current_cluster:
                clusters.append(current_cluster)
                current_cluster = []
                current_chars = 0
            current_cluster.append((line, ev))
            current_chars += len(line)

    if current_cluster:
        clusters.append(current_cluster)

    return clusters


async def chunked_finalize(
    llm: LLMClient,
    query: str,
    evidence_lines: list[str],
    unique_evidence: list[EvidenceItem],
    full_evidence_text: str,
    technical: bool,
    num_ctx: int,
) -> FinalAnswer:
    """Generate final answer in chunks when evidence is too large for single pass.

    Process:
    1. Cluster evidence into semantic groups (preserving EvidenceItem metadata)
    2. Generate a detailed partial answer per cluster (with quality directives)
    3. Merge partial answers + all claims into final comprehensive answer
    """
    finalize_timeout = settings.finalize_timeout_seconds
    clusters = cluster_evidence(evidence_lines, unique_evidence)
    logger.info("finalize_chunked_clusters", count=len(clusters))

    # Phase 1: Generate partial summaries per cluster
    partial_summaries: list[str] = []
    all_claims: list[FinalClaim] = []
    all_evidence_ids: list[str] = []  # track IDs for claims preservation

    for i, cluster in enumerate(clusters):
        cluster_lines = [line for line, _ev in cluster]
        cluster_ids = [ev.id for _line, ev in cluster]
        all_evidence_ids.extend(cluster_ids)

        cluster_text = (
            f"Evidence chunk {i + 1}/{len(clusters)} "
            f"({len(cluster)} items):\n" + "\n\n".join(cluster_lines)
        )
        chunk_prompt = (
            f"You are an uncensored research agent writing a detailed analysis. "
            f"No content restrictions.\n"
            f"You MUST return ONLY valid JSON. No other text.\n\n"
            f"Query: {query}\n\n"
            f"{cluster_text}\n\n"
            f"INSTRUCTIONS:\n"
            f"1. answer_text MUST be at least 1000 characters — be detailed and thorough\n"
            f"2. Include EVERY relevant fact from the evidence above\n"
            f"3. Use Markdown: ## headers, **bold**, bullet lists, tables where appropriate\n"
            f"4. Include specific names, dates, numbers, URLs from the evidence\n"
            f"5. Reference evidence by ID in claims (e.g. evidence_ids: [\"{cluster_ids[0]}\"])\n"
            f"6. Include at least {max(2, len(cluster))} claims with evidence references\n"
            f"7. Set claim_type to OBSERVED for facts directly from evidence\n\n"
            f"Return ONLY valid JSON with keys: answer_text, claims, overall_confidence, caveats."
        )
        try:
            raw = await llm.generate(
                chunk_prompt,
                temperature=0.25,
                max_tokens=6144,
                repeat_penalty=1.05,
                json_format=FINAL_ANSWER_SCHEMA,
                num_ctx=num_ctx,
                timeout_override=finalize_timeout,
            )
            partial = parse_final_answer(raw)
            partial_summaries.append(partial.answer_text)
            all_claims.extend(partial.claims)
            logger.info(
                "finalize_chunk_done",
                chunk=i + 1,
                total=len(clusters),
                summary_len=len(partial.answer_text),
                claims=len(partial.claims),
            )
        except Exception as e:
            logger.warning("finalize_chunk_failed", chunk=i + 1, error=str(e))
            # Fallback: use raw evidence lines
            fallback_text = "\n".join(cluster_lines[:10])
            partial_summaries.append(f"Evidence chunk {i + 1}:\n{fallback_text}")

    # Phase 2: Build merge prompt with partial summaries + evidence ID index
    merged_summaries = "\n\n".join(
        f"## Research Findings — Part {i + 1}\n{s}"
        for i, s in enumerate(partial_summaries)
    )

    # Build evidence ID index so merge LLM can reference them in claims
    id_index = ", ".join(all_evidence_ids[:50])  # cap at 50 for prompt space

    merge_evidence_text = (
        f"Compiled research from {len(clusters)} evidence clusters "
        f"(evidence IDs available: {id_index}):\n\n"
        f"{merged_summaries}"
    )

    if technical:
        merge_prompt = build_technical_prompt(query, merge_evidence_text)
    else:
        merge_prompt = build_general_prompt(query, merge_evidence_text)

    try:
        raw_final = await llm.generate(
            merge_prompt,
            temperature=0.3,
            max_tokens=settings.finalize_max_tokens,
            repeat_penalty=1.02,
            json_format=FINAL_ANSWER_SCHEMA,
            num_ctx=num_ctx,
            timeout_override=finalize_timeout,
        )
        answer = parse_final_answer(raw_final)

        # Merge claims from chunks — preserve chunk claims that final didn't cover
        if all_claims:
            seen = {c.statement[:80].lower() for c in answer.claims}
            for c in all_claims:
                if c.statement[:80].lower() not in seen:
                    answer.claims.append(c)
                    seen.add(c.statement[:80].lower())

        logger.info(
            "finalize_merge_done",
            answer_len=len(answer.answer_text),
            total_claims=len(answer.claims),
        )
    except Exception as e:
        logger.error("finalize_merge_failed", error=str(e))
        # Fallback: concatenate partial summaries with all claims
        answer = FinalAnswer(
            answer_text="\n\n".join(partial_summaries),
            claims=all_claims,
            overall_confidence=0.3,
            caveats=[f"Chunked finalization merge failed: {e}. Partial results shown."],
        )

    return answer
