# LLM Providers

ResearchCore talks to any LLM behind a single [`LLMProvider`](../src/llm/provider.py)
Protocol. Concrete adapters live in [`src/llm/providers/`](../src/llm/providers/).
Swap the backend by setting `RC_LLM_PROVIDER` in `.env` — no code changes,
no redeploy beyond restart.

| `RC_LLM_PROVIDER` | Backend                               | Strict JSON? | Auth          |
| ----------------- | ------------------------------------- | ------------ | ------------- |
| `ollama`          | Ollama `/api/generate` (default)      | Yes (schema) | Optional bearer (`RC_LLM_API_TOKEN`) |
| `openai`          | OpenAI `/v1/chat/completions`         | Yes (schema) | `RC_OPENAI_API_KEY` required         |
| `llama_cpp`       | llama.cpp `server` (OpenAI-compat)    | Yes (schema) | Optional bearer (`RC_LLAMA_CPP_API_KEY`) |

## 1. Ollama (default)

Native `/api/generate` with `format: <json_schema>` for token-level structured
output — the reason we keep a dedicated adapter instead of routing Ollama
through its OpenAI-compatible shim.

```bash
# Pull or create a local model
ollama create researchcore-main -f Modelfile.main
ollama serve   # runs on http://localhost:11434

# .env
RC_LLM_PROVIDER=ollama
RC_LLM_BASE_URL=http://localhost:11434
RC_LLM_MODEL_MAIN=researchcore-main
RC_LLM_MODEL_CRITIC=researchcore-main   # or a separate critic model
RC_LLM_TIMEOUT_SECONDS=300
# Optional bearer token when Ollama is behind an auth proxy:
# RC_LLM_API_TOKEN=...
```

Verify:
```bash
curl http://localhost:11434/api/tags
python -c "from src.llm.factory import build_llm_provider; \
  import asyncio; \
  asyncio.run(build_llm_provider().health_check())"
```

## 2. OpenAI

```bash
# .env
RC_LLM_PROVIDER=openai
RC_OPENAI_BASE_URL=https://api.openai.com/v1
RC_OPENAI_API_KEY=sk-...
RC_OPENAI_MODEL=gpt-4.1-mini  # default — cheap + fast; swap to gpt-5 / gpt-4o for deeper runs
RC_LLM_TIMEOUT_SECONDS=300
```

Missing `RC_OPENAI_API_KEY` raises `LLMConfigError` at startup — never silent.

Structured output uses `response_format: {type: "json_schema", ...}`. Not
every model honors `strict: true`; the adapter defaults to `strict: false`
and the orchestrator validates responses with Pydantic either way.

## 3. llama.cpp (OpenAI-compatible server)

Run the `server` binary shipped with llama.cpp in OpenAI-compat mode:

```bash
# One-time: build or download llama.cpp
./server -m ./models/your-model.gguf --port 8080 --api-key sk-local

# .env
RC_LLM_PROVIDER=llama_cpp
RC_LLAMA_CPP_BASE_URL=http://localhost:8080/v1
RC_LLAMA_CPP_API_KEY=sk-local            # default "sk-no-key-required" also works
RC_LLAMA_CPP_MODEL=local-model
RC_LLM_TIMEOUT_SECONDS=300
```

The adapter is the same class as `openai` (`OpenAICompatibleProvider`); only
`name`, base URL, and key-requirement differ. Any other OpenAI-compatible
server (vLLM, LM Studio, TGI) can be pointed at the same config by setting
`RC_LLM_PROVIDER=llama_cpp` and overriding the URL.

## 4. Provider switching from the CLI (no .env edit)

The CLI accepts three overrides so you can pick a provider in one line:

```bash
python cli.py --provider {ollama|openai|llama_cpp} \
              [--model <name>] [--base-url <url>] \
              [--critic] [--verbose] [--deadline <min>] [query]
```

`--verbose` / `-v` is especially useful when swapping providers or when a
tool returns `success=False` — it prints every HTTP call (model, Serper,
Zyte, Kroki) and all structlog DEBUG events so you can see the exact
request/response pair that went wrong.

Semantics:
- `--provider` maps to `RC_LLM_PROVIDER` and selects the adapter.
- `--model` writes to the right field for that adapter:
  - `ollama` → `llm_model_main` (and `llm_model_critic` so the critic uses the same model)
  - `openai` → `openai_model`
  - `llama_cpp` → `llama_cpp_model`
- `--base-url` maps similarly (`llm_base_url` / `openai_base_url` / `llama_cpp_base_url`).
- API keys are **never** taken from the CLI — they always come from `.env`
  (`RC_OPENAI_API_KEY`, `RC_LLM_API_TOKEN`, `RC_LLAMA_CPP_API_KEY`).

Examples (one-liners):

```bash
# OpenAI with default model (RC_OPENAI_MODEL, gpt-5 out of the box), critic on
python cli.py --provider openai --critic "What's new in TLS 1.3?"

# OpenAI through a custom proxy (Azure, Groq, vLLM, etc.)
python cli.py --provider openai \
              --base-url https://my-proxy/v1 \
              --model gpt-4.1-mini

# llama.cpp server on a non-standard port
python cli.py --provider llama_cpp \
              --base-url http://127.0.0.1:9090/v1 \
              --model Qwen2.5-7B-Instruct

# Local Ollama with a specific tag
python cli.py --provider ollama --model llama3.1:8b
```

## 5. Choosing a provider at runtime (via env)

```bash
# Switch without restart: set in .env, restart the process.
RC_LLM_PROVIDER=openai uvicorn src.api.app:create_app --factory --port 8080
```

Programmatically (tests, embeddings, custom workflows):

```python
from config.settings import Settings
from src.llm.factory import build_llm_provider
from src.llm.client import LLMClient

cfg = Settings(llm_provider="openai", openai_api_key="sk-...")
provider = build_llm_provider(cfg)
client = LLMClient(provider=provider)   # facade stays the same
```

## 6a. Implementing a new provider

1. Create `src/llm/providers/<name>.py` implementing [`LLMProvider`](../src/llm/provider.py):
   - `name: str`, `default_model: str`, `supports_streaming: bool`
   - `async def generate(...) -> LLMResponse`
   - `async def stream(...)` (may raise `NotImplementedError`)
   - `async def health_check() -> bool`
   - `async def close() -> None`
2. Map backend-specific errors to `LLMAuthError` / `LLMRateLimitError` /
   `LLMTimeoutError` / `LLMProviderError`. Fail fast on bad config with
   `LLMConfigError`.
3. Add a branch in [`src/llm/factory.py::build_llm_provider`](../src/llm/factory.py).
4. Add a `Literal` variant to `LLMProviderKind` in
   [`config/settings.py`](../config/settings.py).
5. Add contract tests next to [`tests/test_llm_providers.py`](../tests/test_llm_providers.py).

## 7. Rate limiting & retry (OpenAI / OpenAI-compatible)

Cloud providers enforce per-project RPM / TPM / TPD. When the agent
runs hot (deep research can do 15–30 LLM calls in a minute), those caps
trip easily and the API returns `429` — or, annoyingly, `403
model_not_found` during burst even when the model is configured.

The `OpenAICompatibleProvider` handles both sides:

1. **Client-side pacing** — a `SlidingWindowLimiter` keeps minute and
   day windows of `(timestamp, tokens)` tuples. Before each call it
   waits until sending one more request with the estimated tokens would
   stay inside `RC_OPENAI_RPM_LIMIT`, `RC_OPENAI_TPM_LIMIT`, and
   `RC_OPENAI_TPD_LIMIT`. After the call the estimate is reconciled
   with the real `usage` from the response so windows stay accurate.
2. **Retry with exponential backoff** — on `429` (or `403` whose body
   says `model_not_found`, which OpenAI emits during burst) the adapter
   sleeps `RC_OPENAI_RETRY_BASE_DELAY_S × 2^attempt`, honouring any
   `Retry-After` header, and retries up to
   `RC_OPENAI_MAX_RETRIES` times.
3. **No retries for permanent errors** — `401`, config issues and
   other `403`s still fail fast via `LLMAuthError` / `LLMConfigError`.

Defaults (tier-1 `gpt-4.1-mini`):

```
RC_OPENAI_RPM_LIMIT=500
RC_OPENAI_TPM_LIMIT=200000
RC_OPENAI_TPD_LIMIT=2000000
RC_OPENAI_MAX_RETRIES=3
RC_OPENAI_RETRY_BASE_DELAY_S=2.0
```

Check your actual caps at
[platform.openai.com/settings/organization/limits](https://platform.openai.com/settings/organization/limits)
and raise the env vars accordingly. Set any dimension to `0` to disable
it. `llama.cpp` path ignores the limiter (caps hard-coded to 0 in the
factory) since it has no project quotas.

Observability events:
- `rate_limit_wait` (info) — limiter made the agent sleep before a call.
- `rate_limit_wait_too_long` (warn) — exceeded `max_wait_s` safety cap.
- `llm_retry_after_rate_limit` (warn) — 429/403-burst retry fired.
- `rate_limit_tpd_exceeded` (error) — daily cap reached; raises.

## 8. Observability per call

Every `generate` call logs a `llm_call` event with:

- `provider` — adapter name (`ollama`, `openai`, `llama_cpp`, …)
- `model` — resolved model
- `elapsed_s`
- `input_tokens`, `output_tokens` — from `LLMResponse.usage`
- `finish_reason` (`stop`, `length`, `content_filter`, …)

Truncations log a separate `llm_truncated` warning so they're easy to alert on.
