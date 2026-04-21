# ResearchCore — Architecture

**Status:** Current (2026-04-19). Describes code as-is, not aspirations.

ResearchCore is a deep-research agent: given a natural-language question,
it decomposes the task into stages, drives an LLM through an explicit
phase state machine, calls tools (search / fetch / PDF / Python sandbox),
stores provenance-tagged evidence, and produces an evidence-gated final
answer with per-claim confidence and source attribution.

Supported LLM backends: **Ollama** (native, default), **OpenAI** API,
**llama.cpp** server (OpenAI-compatible mode). Swap via `RC_LLM_PROVIDER`.

---

## 1. High-level view

```
            ┌──────────────┐      ┌──────────────────┐
   CLI ───► │              │      │   EvidenceStore  │
            │  Research    │──────► (SQLite async)   │
   API ───► │  Orchestrator│      └──────────────────┘
            │              │◄────┐
            └──────┬───────┘     │
                   │             │  LLMProvider (Protocol)
                   │             │   ├ OllamaProvider
                   ▼             │   ├ OpenAICompatibleProvider (OpenAI)
            ┌──────────────┐     │   └ OpenAICompatibleProvider (llama.cpp)
            │  ToolRegistry│     │
            └──────────────┘     │
                   │             │  Finalizer router:
       web_search / web_fetch    │   ├ direct
       pdf_read / python_exec    │   ├ sectional
       evidence_* / notes_*      │   ├ two_phase
                                 │   └ chunked
                                 │
                                 ▼
                          ┌─────────────┐
                          │  Critic     │  (optional, off by default)
                          │  Service    │
                          └─────────────┘
```

Request flow:

1. Entry point (`cli.py` or `POST /research`) acquires `LLMClient`, `ToolRegistry`.
2. `ResearchRunner.run(query, deadline, critic_enabled?)` creates a `Session`
   and a `BudgetManager`.
3. The main loop drives `Phase` transitions until a terminal phase.
4. Each step: build context → LLM call → parse → tool execute → persist
   → transition (validated by `state_machine`).
5. Finalization: `finalize()` routes to one of four strategies
   (`direct` / `sectional` / `two_phase` / `chunked`) based on query intent
   and evidence volume.
6. Final answer is persisted and streamed back via SSE.

---

## 2. Layers

```
┌──────────────────────────────────────────────────────────────┐
│  Entry points                                                │
│  cli.py · src/api/{app, routes_research, routes_evidence,    │
│                    routes_health}                            │
├──────────────────────────────────────────────────────────────┤
│  Critic · Finalizer                                          │
│  src/critic/critic.py · src/finalizer/{core, direct,         │
│                    sectional, two_phase, chunked, common}    │
├──────────────────────────────────────────────────────────────┤
│  Orchestrator                                                │
│  src/orchestrator/{runner, state_machine, session,           │
│                    budget, recovery, query_classifier,       │
│                    context_builder, evidence_gatherer,       │
│                    plan_executor, quality_control}           │
├──────────────────────────────────────────────────────────────┤
│  Tools                                                       │
│  src/tools/{registry, web_search, web_fetch, pdf_read,       │
│             python_exec, diagram_gen, evidence, notes,       │
│             query_decomposer, query_expander, relevance}     │
├──────────────────────────────────────────────────────────────┤
│  LLM                                                         │
│  src/llm/provider.py        ← LLMProvider Protocol, errors   │
│  src/llm/providers/ollama.py                                 │
│  src/llm/providers/openai_compatible.py                      │
│  src/llm/factory.py         ← build_llm_provider(settings)   │
│  src/llm/client.py          ← LLMClient facade               │
│  src/llm/{prompts, schemas, response_parser, response_schemas}│
├──────────────────────────────────────────────────────────────┤
│  Memory                                                      │
│  src/scratchpad/ledger.py   ← in-memory working memory       │
│  src/evidence_store/        ← persistent SQLite (async)      │
├──────────────────────────────────────────────────────────────┤
│  Foundation                                                  │
│  config/settings.py (Pydantic BaseSettings)                  │
│  src/logging_/logger.py     (structlog, JSON output)         │
└──────────────────────────────────────────────────────────────┘
```

Dependency direction is top-down only. Foundation layers never import from
upper layers.

---

## 3. LLM provider abstraction

**Contract:** [`src/llm/provider.py`](../src/llm/provider.py) — `LLMProvider` Protocol.

```python
class LLMProvider(Protocol):
    name: str
    default_model: str
    supports_streaming: bool

    async def generate(
        self, *, prompt, system=None, json_schema=None,
        model=None, temperature=None, max_tokens=None,
        num_ctx=None, timeout_s=None, extra_options=None,
    ) -> LLMResponse: ...
    async def stream(self, *, ...) -> AsyncIterator[str]: ...
    async def health_check(self) -> bool: ...
    async def close(self) -> None: ...
```

**Adapters:**

| `RC_LLM_PROVIDER` | Implementation                                  | Wire format                                                | Structured output                                |
| ----------------- | ----------------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------ |
| `ollama`          | `OllamaProvider`                                | `POST /api/generate`                                       | Native `format: <json_schema>` (strict)          |
| `openai`          | `OpenAICompatibleProvider(name="openai")`       | `POST /v1/chat/completions`                                | `response_format: {type: "json_schema", ...}`    |
| `llama_cpp`       | `OpenAICompatibleProvider(name="llama_cpp")`    | `POST /v1/chat/completions` (server in OpenAI-compat mode) | `response_format: {type: "json_schema", ...}`    |

**Factory:** [`src/llm/factory.py::build_llm_provider(settings)`](../src/llm/factory.py).
Reads `settings.llm_provider` and instantiates the right adapter. Missing
credentials raise `LLMConfigError` at construction — fail-fast, never silent.

**Facade:** [`src/llm/client.py::LLMClient`](../src/llm/client.py).
Existing callers (`runner.py`, `finalizer/*`, `critic/critic.py`, tools)
keep their existing `generate()` / `step()` / `generate_stream()` API; the
facade delegates to the configured provider. Tests inject a fake provider
directly via `LLMClient(provider=...)`.

**Errors:** `LLMConfigError`, `LLMProviderError` (and its subclasses
`LLMTimeoutError`, `LLMAuthError`, `LLMRateLimitError`). Narrow categories so
retry policies and user-visible errors can be specific.

**Token accounting:** every `LLMResponse.usage` carries `input_tokens` and
`output_tokens` populated from the backend. Logs record them on every call
(`llm_call` event, JSON).

See [docs/providers.md](providers.md) for step-by-step setup per provider.

---

## 4. Critic — optional, off by default

Critic was historically disabled in the main loop because small local 7B
models returned placeholder JSON (score=0/100) and caused a
CRITIC→EVIDENCE_GATHERING infinite loop.

Current behavior:

- **Default:** `session.critic_enabled = False` — CRITIC phase passes
  through to VALIDATE with one log line. No LLM call. No loop risk.
- **Enable per run** (when using a capable model):
  - CLI: `python cli.py --critic`, then `/critic on` / `/critic off` at runtime.
  - API: `POST /research {"query": "...", "critic_enabled": true}`.
  - Global default (optional): `RC_CRITIC_ENABLED_DEFAULT=true`.
- **Bounded iterations:** when critic rejects the candidate answer, the
  loop returns to EVIDENCE_GATHERING and re-enters CRITIC again.
  `settings.critic_max_iterations` (default `2`) caps the review→gather
  cycles; after the cap the run proceeds to VALIDATE regardless.
- **Crash-safe:** any exception in the critic pass logs
  `critic_phase_crashed` and falls through to VALIDATE — it never blocks
  a run.

Implementation: [`src/orchestrator/runner.py::_handle_critic`](../src/orchestrator/runner.py)
and [`src/critic/critic.py::run_critic`](../src/critic/critic.py).
Session state on gate: `session.critic_enabled`, `session.critic_iterations`.

See [docs/critic.md](critic.md) for guidance on when to turn it on.

---

## 5. Orchestrator state machine

Phases (enum `Phase` in [`src/llm/response_schemas.py`](../src/llm/response_schemas.py)):

```
INTAKE → PLAN → EVIDENCE_GATHERING → ANALYSIS → VERIFY → SYNTHESIZE
                         ▲                                   │
                         └──── CRITIC (optional) ◄───────────┘
                                    │
                                    ▼
                               VALIDATE → FINALIZE / TIMEOUT_FINALIZE
```

- **Transitions:** validated by `state_machine.validate_transition` with
  guards (e.g. VERIFY requires a candidate answer).
- **Routing:** [`query_classifier.py`](../src/orchestrator/query_classifier.py)
  classifies a query as `SIMPLE | MODERATE | COMPLEX` and reroutes around
  heavy phases for simple queries (`settings.routing_enabled`).
- **Decomposition gating:** the multi-stage REASONING decomposition (6 stages
  × 4 queries) in `runner._decompose_query` runs **only for `COMPLEX`**
  queries on first entry to `EVIDENCE_GATHERING`. `SIMPLE` and `MODERATE`
  queries fall through to the regular per-step loop, which issues one
  targeted search per iteration.
- **Recovery:** [`recovery.py::RecoveryPolicy`](../src/orchestrator/recovery.py)
  tracks consecutive parse failures / tool failures, detects stale goals,
  dedups searches, and forces phase transitions when stuck. Caps via
  `settings.max_parse_failures`, `max_tool_failures`, `max_evidence_steps`,
  `max_phase_steps`, `stale_goal_threshold`.
- **Budget:** [`budget.py::BudgetManager`](../src/orchestrator/budget.py) is
  wall-clock-based with four degradation tiers: WIDE_SEARCH (>50%) →
  GAP_CLOSING (50–20%) → STRONGEST_ONLY (20–5%) → FINALIZE_NOW (<5%).

---

## 6. Finalizer strategies

Entry: [`src/finalizer/core.py::finalize`](../src/finalizer/core.py). The router
picks one of four strategies based on intent and evidence volume:

| Strategy    | When used                                               | Notes                                                          |
| ----------- | ------------------------------------------------------- | -------------------------------------------------------------- |
| `direct`    | intent ∈ {fact, decision, clarify}                      | Single LLM call, concise answer.                               |
| `sectional` | intent=learn + technical query, `sectional_enabled=on`  | Outline → per-section generation. Best for 7B context limits.  |
| `two_phase` | General fallback                                        | Overview → detailed expansion.                                 |
| `chunked`   | `len(evidence) > finalize_chunk_threshold`              | Split evidence into chunks, finalize each, assemble.           |

All strategies route through `common.enforce_evidence_gating` — claims
without evidence are dropped or marked `UNKNOWN`.

Fallback chain: `sectional` → `two_phase` → `chunked` → `direct`
(each strategy catches its exceptions and logs `finalize_strategy_failed`).

---

## 7. Evidence store & memory model

- **Ledger** (in-memory, per run) — `step_summaries` (rolling, LLM-compressed
  every N steps) and `hypotheses` (max 5). Feeds context into the next step.
- **Evidence store** (SQLAlchemy async + SQLite) — three tables:
  - `research_runs` — run metadata, status, final_answer JSON.
  - `evidence` — claim, source_url, source_date, confidence, quality_tier
    (`tier_1`/`tier_2`/`tier_3`), claim_type
    (OBSERVED/INFERRED/ESTIMATED/UNKNOWN). Auto-saved search snippets are
    tagged `OBSERVED` with `source_date` from the Serper SERP when Google
    surfaces one; LLM-invoked `add_evidence` tool calls set both fields
    explicitly per tool schema. `quality_tier` is assigned by the
    prompt-driven source ranker (§11.2) rather than a hardcoded domain
    list, so primary specs (RFCs, standards bodies, docs.python.org) get
    `tier_1` regardless of domain suffix.
  - `step_log` — full per-step record: `llm_request`, `llm_response`,
    `parsed_response`, `tool_*`, `error`. Enough to replay any run.
- **Scratchpad files** — per-run files in `artifacts/{run_id}/` for
  notes_read/notes_write.

---

## 8. Tools

Registry: [`src/tools/registry.py`](../src/tools/registry.py). Phase-gated via
`settings.phase_tools` (which tool names are allowed in which phase).

| Tool             | Backend                              | Notes                                                    |
| ---------------- | ------------------------------------ | -------------------------------------------------------- |
| `web_search`     | Serper (Google wrapper)              | Requires `RC_SERPER_API_KEY`.                            |
| `web_fetch`      | Zyte                                 | Requires `RC_ZYTE_API_KEY`. Auto-swapped to `pdf_read`.  |
| `pdf_read`       | Zyte                                 | Text extraction from `.pdf` URLs.                        |
| `python_exec`    | Docker sandbox                       | `researchcore-sandbox` image, no network, memory-capped. |
| `diagram_gen`    | OpenAI (Mermaid code) + Kroki render | Requires `RC_OPENAI_API_KEY` and `RC_KROKI_BASE_URL`.    |
| `evidence_write` | internal (EvidenceRepository)        | Model-driven provenance.                                 |
| `notes_read`     | filesystem (`artifacts/{run_id}/`)   | Scratchpad read.                                         |
| `notes_write`    | filesystem                           | Scratchpad write.                                        |

---

## 9. Configuration

All settings flow through [`config/settings.py`](../config/settings.py) (Pydantic
`BaseSettings`, prefix `RC_`). See [`.env.example`](../.env.example) for the
full list with defaults.

**Security:** secrets default to empty strings. Providers and tools that
require them raise `LLMConfigError` / refuse to run. Never commit real
credentials to `config/settings.py`.

Key flags:

- `RC_LLM_PROVIDER` — `ollama` (default) / `openai` / `llama_cpp`.
- `RC_CRITIC_ENABLED_DEFAULT` — global critic default (`false`).
- `RC_CRITIC_MAX_ITERATIONS` — cap on critic review cycles.
- `RC_ROUTING_ENABLED` — skip heavy phases for simple queries.
- `RC_SECTIONAL_FINALIZE_ENABLED` — route `learn`-intent technical queries
  through sectional finalization.

---

## 9a. Output rendering (CLI and API are identical)

Both the CLI and the REST API funnel the final answer through a single
formatter — [`src/formatters.py::format_answer_markdown`](../src/formatters.py) —
so one research run produces the same Markdown report no matter how it's
consumed.

- **CLI** — `format_answer` in `cli.py` is a thin wrapper that adds a
  leading blank line and prints the result to stdout.
- **REST** — `GET /research/{run_id}/markdown` returns the same text with
  `Content-Type: text/markdown; charset=utf-8`. The SSE `done` event
  additionally carries an `answer_markdown` field so streaming clients can
  render the report without waiting for a second request.

The formatter strips inline `[ev_xxx]` evidence references from the prose
(they're only allowed in `FinalClaim.evidence_ids`), renders claims as a
numbered list without per-claim type/confidence labels, and ends with a
single overall-reliability line + a Markdown-link `## Sources` section
emitted by the finalize prompt.

## 9b. Prompt-driven decision points

Historically the pipeline made several routing and scoring decisions with
regex heuristics or hardcoded tables. Those did not generalise past English
SERP titles and domain suffixes. Three of the most consequential have been
replaced with self-contained LLM prompts, each with a strict JSON contract
and crash-safe regex/default fallback.

### 9b.1 Query classifier
[`src/orchestrator/llm_classifier.py`](../src/orchestrator/llm_classifier.py)

- **Input:** natural-language query.
- **Output:** `(QueryComplexity, QueryIntent, reasoning)`.
- **Key rule in the prompt:** "What's new in X?" / "Updates to X?" where X
  is a protocol, standard, algorithm, or architecture is NEVER
  `simple/fact`. It is at least `complex/learn`. This single rule corrects
  the most common misrouting in the old regex classifier.
- **Fallback:** on any failure, the caller in
  [`runner.py`](../src/orchestrator/runner.py) uses the original regex
  classifier from `query_classifier.py`.

### 9b.2 Source ranker
[`src/tools/source_ranker.py`](../src/tools/source_ranker.py)

- **Input:** query + list of search results (`url`, `title`, `snippet`,
  optional `date`) + optional `AuthorityProfile` from §9b.2a.
- **Output:** per-URL `(tier T1|T2|T3|T4, relevance 0..1, reason)`.
- **Replaces:** the old quality_tier assignment, which mapped `.gov`/`.edu`
  to T1 and everything else to T3 — RFCs at `datatracker.ietf.org` and
  academic papers at `arxiv.org` used to land in T3.
- **Used by:** `runner._auto_save_search_evidence` — results are
  re-ordered by `(0.6 * tier_weight + 0.4 * relevance)` before the top-5
  slice, and each saved evidence item carries the ranker's `quality_tier`.
- **Authority profile integration:** when `session.authority_profile` is
  present, it's rendered into the ranker prompt as ground truth. URLs
  matching a listed primary domain default to T1 and secondary to T2
  — justifying any deviation in the `reason`. This keeps tiering
  consistent across search batches within a run.
- **Fallback:** on any failure the ranker returns `{}`; the SERP order is
  preserved and the evidence repository assigns default tiering.

### 9b.2a Authority profile
[`src/tools/authority_profile.py`](../src/tools/authority_profile.py)

- **Input:** raw query.
- **Output:** `AuthorityProfile` with a `topic` description, a list of
  `primary_authorities` (canonical owners — e.g. Microsoft for C#, IETF
  for RFCs, rust-lang.org for Rust), a list of `secondary_authorities`
  (reputable secondary venues — Cloudflare blog, Jon Skeet, etc.), and a
  short `reasoning` sentence.
- **Why:** the source ranker alone judged each URL against a generic
  rubric — two batches of results for the same query could end up with
  inconsistent tiering because each call rediscovered "who owns this
  topic" independently. The profile is a ONE-TIME upstream decision made
  right after the empathy step. Every subsequent ranker call reuses it
  as ground truth, so a URL on a listed primary domain reliably lands in
  T1 across the whole run.
- **Stored on:** `session.authority_profile`, threaded into every
  `rank_sources` call.
- **Fallback:** on any failure `session.authority_profile` is `None` and
  the ranker falls back to its generic rubric — runs never block on
  this step.

### 9b.3 Query empathy — "what does the user actually want?"
[`src/orchestrator/query_empathy.py`](../src/orchestrator/query_empathy.py)

- **Input:** raw query.
- **Output:** `UserBrief` with five short fields —
  `what_user_wants`, `expected_shape`, `must_include`, `must_avoid`,
  `audience_level`.
- **Why:** classification decides pipeline shape but not ANSWER shape.
  Two `complex/learn` queries can want radically different deliverables
  (a C# beginner asking "что такое делегаты" wants minimal code; a
  distributed-systems learner asking about Raft wants a state-machine
  walkthrough). The brief conditions the finalizer on the expected
  deliverable so sectional generation stops producing generic
  "Background / Key Features / Implications" reports when code is the
  right answer.
- **Threaded through:** `session.user_brief` →
  `finalize()` → `sectional_finalize()` → `_generate_section()`. The
  brief renders as a `USER BRIEF` block in the section prompt with
  `MUST_INCLUDE` / `MUST_AVOID` directives.
- **Fallback:** on any failure the brief is `None` and the finalizer
  uses its generic defaults — no run ever blocks on this step.

### 9b.4 Claim extractor
[`src/tools/claim_extractor.py`](../src/tools/claim_extractor.py)

- **Input:** query + one fetched page's (`url`, `title`, `text`).
- **Output:** up to 8 query-relevant claims, each with a verbatim quote
  and a self-rated relevance score.
- **Replaces:** the previous path that saved `chunks[:3]` of blind 500-char
  prefixes — for an RFC this was almost always the boilerplate intro. The
  extractor is told to prefer numbers, RFC section references, named
  algorithms, removed/added features, and concrete API diffs over
  marketing summaries.
- **Used by:** `runner._perform_deep_fetch` (the post-search deep-read
  step). On failure the legacy 500-char chunk path still runs so the run
  never loses evidence.

---

## 10. Observability

- **Logging:** [`src/logging_/logger.py`](../src/logging_/logger.py) configures
  structlog with `merge_contextvars`, ISO timestamps, JSON or console
  renderer (`RC_LOG_FORMAT`).
- **Event names:** `llm_call`, `llm_stream_done`, `llm_call_timeout`,
  `llm_truncated`, `tool_executed`, `phase_transition`, `critic_phase_crashed`,
  `step_parse_failed`, `zombie_cleanup`, etc. Grep on event name, not message.
- **Token usage:** each `llm_call` log event includes `input_tokens` and
  `output_tokens` — we have a real `Usage` type across providers now.
- **Run replay:** `step_log` table captures request+response+tool IO for
  every step. `GET /research/{run_id}/dump` streams a flat text bundle.

---

## 11. Testing

- `tests/test_llm_providers.py` — contract tests for `OllamaProvider`,
  `OpenAICompatibleProvider`, factory, and facade, using
  `httpx.MockTransport` (no network).
- `tests/test_critic_finalizer.py`, `tests/test_finalizer.py` — finalizer
  routing + fallback behavior.
- `tests/test_state_machine.py` — phase transition guards.
- `tests/test_recovery.py` — anti-stuck behavior.
- `tests/test_evidence_store.py` — async SQLite CRUD.
- `tests/test_llm_layer.py` — facade init, prompt builder, schemas.

Run: `pytest` (all), `pytest tests/test_llm_providers.py -v` (layer).

---

## 12. Extending

**Add a new LLM provider:**
1. Implement `LLMProvider` in `src/llm/providers/<name>.py`.
2. Add a branch in `src/llm/factory.py::build_llm_provider`.
3. Add a `Literal` variant to `LLMProviderKind` in `config/settings.py`.
4. Add contract tests alongside `tests/test_llm_providers.py`.

**Add a new tool:**
1. Create `src/tools/<name>.py` with async handler signature
   `async def handler(arguments: dict, **kwargs) -> ToolResult`.
2. Register in `ToolRegistry._auto_register`.
3. Add to `settings.phase_tools` where applicable.
4. Add tests in `tests/test_tools_layer.py`.

**Add a new finalization strategy:**
1. Add `src/finalizer/<strategy>.py` with `async def <strategy>_finalize(...)`.
2. Add routing case in `src/finalizer/core.py::finalize`.
3. Reuse `common.enforce_evidence_gating` — never bypass evidence gating.
