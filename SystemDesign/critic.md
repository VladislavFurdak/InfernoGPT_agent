# Critic — when to turn it on

The critic phase runs an adversarial review of the candidate answer against
the gathered evidence. When the review fails, the loop returns to
EVIDENCE_GATHERING to close the gaps, then re-enters CRITIC — up to
`settings.critic_max_iterations` times.

**Critic is OFF by default.** This is a deliberate choice; historically it
caused runaway loops with small local models that returned placeholder JSON.

## Quick answer: when to enable

| Situation                                                     | Recommendation       |
| ------------------------------------------------------------- | -------------------- |
| Using Ollama with a 7B local model                            | **Leave off.**       |
| Using Ollama with a 70B+ local model                          | Try `--critic`, watch for loops. |
| Using OpenAI (`gpt-4o`, `gpt-5`, o-series)                    | **Turn on** for high-stakes runs. |
| Using llama.cpp with a strong quantized 70B model             | Turn on, watch loops. |
| Running a smoke test or demo                                  | Leave off (faster).  |
| Running an evaluation / golden-set CI                         | Turn on — you want the stricter filter. |

## How to enable

### CLI

```bash
# Enable for the whole session
python cli.py --critic

# Or toggle inside the interactive loop
research> /critic on
research> /critic off
research> /critic        # show current state
research> /provider      # show provider/model/critic status
```

### REST API

```bash
curl -X POST http://localhost:8080/research \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the state of GPT-5 benchmarks vs Claude 4.5?",
    "critic_enabled": true
  }'
```

When `critic_enabled` is omitted the server uses
`settings.critic_enabled_default` (false unless overridden via
`RC_CRITIC_ENABLED_DEFAULT=true`).

### Globally (environment)

```bash
# .env
RC_CRITIC_ENABLED_DEFAULT=true
RC_CRITIC_MAX_ITERATIONS=2
```

## What the critic does

1. Builds a structured JSON request: `{query, candidate_answer, evidence_items[]}`.
2. Asks the critic model to return a verdict, score (0–100), major issues,
   and fixes.
3. The orchestrator maps the verdict:
   - `pass` / `weak_pass` → proceed to VALIDATE.
   - `revise` / `fail` → back to EVIDENCE_GATHERING with `major_issues` and
     `fixes` propagated to the next prompt as targeted search queries.
4. After `critic_max_iterations` (default 2) the run proceeds to VALIDATE
   regardless, to protect the budget.

## Safety guarantees

- **Crash-safe.** If the critic call raises, the orchestrator logs
  `critic_phase_crashed` and falls through to VALIDATE. The run never
  hangs on a failing critic.
- **Bounded.** `critic_iterations` is capped. No infinite review→gather loop.
- **Gated.** When `critic_enabled=False` the phase is a no-op pass-through.
  There is no LLM call and no DB write in the disabled path.

## Related code

- Gate & loop control — [`src/orchestrator/runner.py::_handle_critic`](../src/orchestrator/runner.py)
- Critic prompt + parsing — [`src/critic/critic.py`](../src/critic/critic.py)
- Verdict schema — [`src/llm/response_schemas.py::CriticResult`](../src/llm/response_schemas.py)
- Session gate — [`src/orchestrator/session.py::Session.critic_enabled`](../src/orchestrator/session.py)
- Settings — [`config/settings.py`](../config/settings.py) fields
  `critic_enabled_default`, `critic_max_iterations`
