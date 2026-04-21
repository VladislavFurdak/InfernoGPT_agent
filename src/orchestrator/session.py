"""Session state for a single research run."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.llm.response_parser import Phase
from src.orchestrator.query_classifier import QueryComplexity
from src.orchestrator.query_empathy import UserBrief
from src.tools.authority_profile import AuthorityProfile


@dataclass
class SubQuery:
    """A specific search query within a research stage."""
    query: str
    searched: bool = False
    evidence_count: int = 0


@dataclass
class ResearchStage:
    """A high-level research stage containing multiple search queries."""
    name: str
    description: str
    search_queries: list[SubQuery] = field(default_factory=list)
    done: bool = False

    @property
    def current_query(self) -> SubQuery | None:
        """Get next unsearched query in this stage."""
        for sq in self.search_queries:
            if not sq.searched:
                return sq
        return None

    @property
    def all_searched(self) -> bool:
        return all(sq.searched for sq in self.search_queries) if self.search_queries else True

    @property
    def total_evidence(self) -> int:
        return sum(sq.evidence_count for sq in self.search_queries)


@dataclass
class Session:
    """Mutable state for a single research run."""

    run_id: str
    query: str
    phase: Phase = Phase.INTAKE
    step_count: int = 0
    candidate_answer: str | None = None
    last_tool_result: str | None = None
    retry_counts: dict[str, int] = field(default_factory=dict)
    _cancelled: bool = False
    searched_queries: list[str] = field(default_factory=list)
    fetched_urls: list[str] = field(default_factory=list)
    phase_step_counts: dict[str, int] = field(default_factory=dict)

    # Query complexity routing
    complexity: QueryComplexity = QueryComplexity.COMPLEX

    # Query intent — determines answer format/depth
    intent: str = "learn"  # fact | decision | learn | clarify

    # Empathy brief: what the user actually wants from the answer.
    # Built once after classification and threaded into finalizer prompts.
    # None when the empathy step failed; finalizer falls back to defaults.
    user_brief: UserBrief | None = None

    # Authority profile: per-query canonical sources of truth for the topic
    # (e.g. Microsoft for C#, IETF for RFCs). Built once after empathy and
    # passed by reference into every source_ranker call so URL tiering stays
    # consistent across batches. None when the profile step failed; ranker
    # falls back to its generic rubric.
    authority_profile: AuthorityProfile | None = None

    # Hierarchical research plan: stages → search queries
    research_stages: list[ResearchStage] = field(default_factory=list)
    current_stage_idx: int = 0

    # Auto-generated diagram path (orchestrator-driven, not model-driven)
    diagram_path: str | None = None

    # Critic feedback — actionable issues to address in next EVIDENCE_GATHERING round
    critic_search_queries: list[str] = field(default_factory=list)
    critic_issues_summary: str = ""

    # Critic gate — OFF by default. Turn on per-run via CLI --critic or API payload.
    # When False, CRITIC phase is a no-op pass-through to VALIDATE.
    critic_enabled: bool = False
    # How many critic→fix cycles have been consumed this run.
    critic_iterations: int = 0

    @property
    def has_candidate_answer(self) -> bool:
        return self.candidate_answer is not None

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    @property
    def current_stage(self) -> ResearchStage | None:
        if self.current_stage_idx < len(self.research_stages):
            return self.research_stages[self.current_stage_idx]
        return None

    @property
    def current_sub_query(self) -> SubQuery | None:
        """Get the current unsearched query from the current stage."""
        stage = self.current_stage
        if stage:
            return stage.current_query
        return None

    @property
    def all_stages_done(self) -> bool:
        return all(s.done for s in self.research_stages) if self.research_stages else False

    def advance_stage(self) -> ResearchStage | None:
        """Mark current stage done and move to next. Returns next or None."""
        if self.current_stage:
            self.current_stage.done = True
        self.current_stage_idx += 1
        return self.current_stage

    def mark_current_query_searched(self) -> None:
        """Mark the current sub-query as searched."""
        sq = self.current_sub_query
        if sq:
            sq.searched = True

    def increment_current_evidence(self, count: int = 1) -> None:
        """Add evidence count to current sub-query and check stage completion."""
        sq = self.current_sub_query
        if sq:
            sq.evidence_count += count

    def get_research_progress(self) -> str:
        """Get a human-readable progress summary."""
        if not self.research_stages:
            return ""
        done = sum(1 for s in self.research_stages if s.done)
        total = len(self.research_stages)
        stage = self.current_stage
        if not stage:
            return f"All {total} research stages complete"
        queries_done = sum(1 for sq in stage.search_queries if sq.searched)
        queries_total = len(stage.search_queries)
        return (
            f"Stage {done+1}/{total}: {stage.name} "
            f"(queries: {queries_done}/{queries_total}, evidence: {stage.total_evidence})"
        )

    def cancel(self) -> None:
        self._cancelled = True

    def increment_step(self) -> int:
        self.step_count += 1
        return self.step_count

    def increment_retry(self, branch_key: str = "default") -> int:
        count = self.retry_counts.get(branch_key, 0) + 1
        self.retry_counts[branch_key] = count
        return count

    def get_retry_count(self, branch_key: str = "default") -> int:
        return self.retry_counts.get(branch_key, 0)

    def increment_phase_steps(self, phase: Phase) -> int:
        count = self.phase_step_counts.get(phase.value, 0) + 1
        self.phase_step_counts[phase.value] = count
        return count

    def get_phase_steps(self, phase: Phase) -> int:
        return self.phase_step_counts.get(phase.value, 0)

    def add_searched_query(self, query: str) -> None:
        normalized = query.strip().lower()
        if normalized not in [q.lower() for q in self.searched_queries]:
            self.searched_queries.append(query.strip())

    def add_fetched_url(self, url: str) -> None:
        if url not in self.fetched_urls:
            self.fetched_urls.append(url)
