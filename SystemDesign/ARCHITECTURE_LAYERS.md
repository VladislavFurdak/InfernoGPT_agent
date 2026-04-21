# ResearchCore — Architecture Layers

**Status:** Current (2026-04-19). Companion to [ARCHITECTURE.md](ARCHITECTURE.md)
focused on module-level responsibilities.

## Layer Diagram

```
┌──────────────────────────────────────────────────────────────┐
│  Entry points                                                │  cli.py, api/app, routes_*
├──────────────────────────────────────────────────────────────┤
│  Critic (optional, off by default) · Finalizer (4 strategies)│  src/critic, src/finalizer
├──────────────────────────────────────────────────────────────┤
│  Orchestrator · state machine · recovery · budgets           │  src/orchestrator
├──────────────────────────────────────────────────────────────┤
│  Tool registry + tools                                       │  src/tools
├──────────────────────────────────────────────────────────────┤
│  LLM facade + Protocol + provider adapters                   │  src/llm
│    provider.py      — LLMProvider Protocol, Usage, errors    │
│    providers/       — OllamaProvider, OpenAICompatibleProvider│
│    factory.py       — build_llm_provider(settings)           │
│    client.py        — LLMClient facade                       │
├──────────────────────────────────────────────────────────────┤
│  Memory: Ledger (in-memory) · Evidence store (SQLite async)  │  src/scratchpad, src/evidence_store
├──────────────────────────────────────────────────────────────┤
│  Foundation: settings · structured logging                   │  config, src/logging_
└──────────────────────────────────────────────────────────────┘
```

Dependency direction is strictly top-down.

---

## Layer responsibilities

### Foundation — `config/` + `src/logging_/`

- **`config/settings.py`** — `Settings` (Pydantic `BaseSettings`, prefix `RC_`).
  All knobs (LLM endpoints, timeouts, phase-tool matrix, degradation thresholds,
  recovery limits, critic gate, provider kind) live here.
  **Secrets default to empty strings.** Providers that need them fail-fast at
  construction.
- **`config/tool_schemas.py`** — JSON schema for tool arguments (validated on
  the LLM side).
- **`src/logging_/logger.py`** — structlog bootstrap: JSON or console renderer,
  contextvars merge. Callers use `get_logger(__name__)`.

### Memory — `src/scratchpad/` + `src/evidence_store/`

- **`Ledger`** (in-memory per run) — `step_summaries` (rolling,
  LLM-compressed every `summarize_every_n_steps` steps) and `hypotheses`
  (max 5). Feeds the next LLM call's context.
- **`EvidenceStore`** (SQLAlchemy async on `aiosqlite`) — three tables:
  - `research_runs` (metadata, status, `final_answer` JSON).
  - `evidence` (claim, source, quality tier, confidence, claim_type).
  - `step_log` (full per-step LLM request/response + tool I/O; replayable).

### LLM — `src/llm/`

Refactored from a monolith into Protocol + adapters + facade.

- **`provider.py`** — `LLMProvider` Protocol, `LLMResponse`, `Usage`,
  `LLMConfigError`, `LLMProviderError`, `LLMTimeoutError`, `LLMAuthError`,
  `LLMRateLimitError`.
- **`providers/ollama.py`** — `OllamaProvider`. Native `/api/generate` with
  `format: <json_schema>` for strict structured output at token level.
  Internal semaphore serializes GPU calls.
- **`providers/openai_compatible.py`** — `OpenAICompatibleProvider`. Talks
  `/v1/chat/completions`. Works with OpenAI API, llama.cpp `server`, LM Studio,
  vLLM — anything OpenAI-compatible. Structured output via
  `response_format: {type: "json_schema", ...}`.
- **`factory.py::build_llm_provider`** — single place that maps
  `settings.llm_provider` → concrete adapter. `openai` requires an API key
  or raises `LLMConfigError`.
- **`client.py::LLMClient`** — thin facade preserving the legacy public API
  (`generate`, `generate_stream`, `step`, `health_check`, `close`).
  Callers in the orchestrator / finalizer / critic don't know which adapter
  is under the hood. Tests inject a fake via `LLMClient(provider=...)`.
- **`prompts.py`** — phase-specific system prompts + `build_context_message`.
- **`schemas.py`** — per-phase JSON schemas for structured output.
- **`response_parser.py`** — JSON extraction with brace matching, markdown
  fence stripping, phase-name aliasing, confidence normalization; produces
  Pydantic `LLMStepResponse` / `FinalAnswer` / `CriticResult`.

### Tools — `src/tools/`

- **`ToolRegistry`** — maps tool name → async handler. Phase-gated via
  `settings.phase_tools`. Execute with `registry.execute(name, args, phase=..., repo=..., run_id=..., step_number=...)`.
- Concrete tools: `web_search` (Serper), `web_fetch` (Zyte),
  `pdf_read` (Zyte), `python_exec` (Docker sandbox), `diagram_gen` (OpenAI +
  Kroki), `evidence_write`, `notes_read`, `notes_write`.
- Helpers: `query_decomposer` (plan decomposition), `query_expander`
  (search query variation), `relevance` (TF-IDF scoring for search filtering),
  `locale_detector`.

### Orchestrator — `src/orchestrator/`

- **`ResearchRunner`** — orchestrates a full run. `__init__(llm, tools, on_step=None, *, critic_enabled=None)`. `run(query, deadline_minutes, run_id=None, *, critic_enabled=None)`.
- **`state_machine.py`** — `Phase` transitions with guards
  (`validate_transition`, `is_terminal`).
- **`session.py::Session`** — per-run mutable state (phase, step_count,
  research_stages, searched_queries, fetched_urls, `critic_enabled`,
  `critic_iterations`).
- **`budget.py::BudgetManager`** — wall-clock budget with four degradation
  tiers.
- **`recovery.py::RecoveryPolicy`** — anti-stuck logic: parse/tool failure
  tracking, stale goal detection, forced tool injection, search dedup,
  phase step caps.
- **`query_classifier.py`** — classifies query complexity
  (`SIMPLE|MODERATE|COMPLEX`) and reroutes heavy phases when `routing_enabled`.
- **`context_builder.py`**, **`evidence_gatherer.py`**,
  **`plan_executor.py`**, **`quality_control.py`** — mixins consumed by
  `ResearchRunner` during a step (context assembly, parallel search/fetch,
  research-plan execution, validator pass).

### Critic — `src/critic/`

- **`run_critic(llm, query, candidate_answer, evidence)`** → `CriticResult`
  with `verdict ∈ {pass, weak_pass, revise, fail}`, `overall_score_100`,
  `major_issues`, `fixes`.
- **Gated by `Session.critic_enabled`** (off by default).
  `ResearchRunner._handle_critic` honors the gate, caps iterations at
  `settings.critic_max_iterations`, and is crash-safe (exception → VALIDATE).

### Finalizer — `src/finalizer/`

- **`core.py::finalize`** — router. Chooses `direct` / `sectional` /
  `two_phase` / `chunked` by intent and evidence volume.
- **`common.py::enforce_evidence_gating`** — mandatory filter: every claim
  must reference an evidence_id.
- Strategies:
  - `direct.py` — single LLM call for fact/decision/clarify intents.
  - `sectional.py` — outline → per-section generation. Biggest file; heavy
    prompt template for 7B context limits.
  - `two_phase.py` — overview → detailed.
  - `chunked.py` — split evidence into chunks, finalize each, assemble.
- Fallback chain: sectional → two_phase → chunked → direct.

### Entry points — `cli.py` + `src/api/`

- **`cli.py`** — interactive console. Argparse for `--critic`, `--deadline`,
  one-shot `query` positional. Slash commands `/critic [on|off]`,
  `/provider`, `/deadline`, `/history`, `/last`, `/help`, `/quit`.
- **`src/api/app.py`** — FastAPI app factory, lifespan (init_db, zombie
  cleanup, graceful shutdown of running tasks).
- **`src/api/routes_research.py`** — `POST /research`,
  `GET /research/{id}`, `GET /research/{id}/stream` (SSE),
  `DELETE /research/{id}`. Request body accepts `critic_enabled`
  (optional, off when omitted).
- **`src/api/routes_evidence.py`**, **`routes_health.py`** — secondary
  endpoints.
