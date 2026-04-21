# CLAUDE.md — working rules for this repo

These rules apply to any code change an AI assistant (Claude) makes in
this repository. Keep this file short; prefer linking to canonical docs
over duplicating them.

## SystemDesign synchronization (mandatory)

After **every** change that touches code, configuration, CLI flags, API
payloads, or public contracts, the assistant MUST:

1. Re-read the affected files under [`SystemDesign/`](SystemDesign/):
   - [`ARCHITECTURE.md`](SystemDesign/ARCHITECTURE.md) — system overview + layers
   - [`ARCHITECTURE_LAYERS.md`](SystemDesign/ARCHITECTURE_LAYERS.md) — module-level layer map
   - [`providers.md`](SystemDesign/providers.md) — LLM provider setup
   - [`critic.md`](SystemDesign/critic.md) — critic phase behavior
   - [`SETUP.md`](SystemDesign/SETUP.md) — setup guide
2. Decide whether the change invalidates anything documented.
3. **If yes:** update the doc(s) in the same commit. Keep the narrative
   accurate — never leave a stale description.
4. **If no:** no action needed. Don't edit docs for the sake of editing.

Trigger examples that almost always require a doc update:

- Adding, renaming, or removing a public entry point (CLI flag, REST route,
  request/response field, class exposed from a package).
- Changing the `LLMProvider` Protocol, the factory dispatch, or settings
  keys that appear in `.env.example`.
- Adding or removing a phase in the orchestrator state machine, or
  changing its gating (e.g. critic default).
- Introducing a new tool, finalizer strategy, or storage table.

Changes that usually do **not** need a doc update:

- Bug fix that preserves the public contract.
- Internal refactor behind an unchanged Protocol/facade.
- Test-only edits, logging tweaks, dependency bumps without behavior change.

## Conventions

- Python 3.11+. Prefer dataclasses for value objects, Pydantic only at
  boundaries (API DTOs, LLM structured output).
- Secrets default to empty strings in `config/settings.py`. **Never commit
  real credentials.** Providers/tools that require a key raise
  `LLMConfigError` at construction — fail-fast.
- New LLM backends go in `src/llm/providers/<name>.py` and must implement
  [`LLMProvider`](src/llm/provider.py). Wire them via
  [`src/llm/factory.py`](src/llm/factory.py).
- Features that can be toggled per-run (like the critic) take a
  `<feature>_enabled` flag on `Session`, a CLI switch, an API field, and a
  `settings.<feature>_enabled_default`. The feature must be crash-safe: if
  it raises, the orchestrator logs and falls through — never hangs a run.

## Testing

- Run `pytest` after non-trivial code changes. Known pre-existing failures
  (state_machine guards, query_expander private-import tests) are tolerated
  but should not be masked by new regressions.
- Provider tests use `httpx.MockTransport` — never hit the real network.

## Commit etiquette

- Create a new commit; don't amend someone else's published commit.
- Do not skip pre-commit hooks (`--no-verify`) unless explicitly asked.
- Don't run destructive git operations (`reset --hard`, force-push, branch
  deletion) without explicit user confirmation.

---

Last updated: 2026-04-19.
