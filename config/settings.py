"""Central configuration for ResearchCore. All settings flow from here.

Secrets (API keys, tokens) default to empty strings. Providers that require
them must validate presence at construction time and fail fast.
"""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProviderKind = Literal["ollama", "openai", "llama_cpp"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RC_",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM provider selection ---
    # "ollama"     — native /api/generate with format: json_schema (structured output)
    # "openai"     — OpenAI /v1/chat/completions (response_format json_schema)
    # "llama_cpp"  — llama.cpp server in OpenAI-compatible mode (./server -m ... --port 8080)
    llm_provider: LLMProviderKind = "ollama"

    # --- LLM common ---
    llm_base_url: str = "http://localhost:11434"  # Ollama default; without /v1 suffix
    llm_api_token: str = ""        # Bearer token for authenticated remote endpoint
    llm_verify_ssl: bool = True    # set False for self-signed certs
    llm_model_main: str = "researchcore-main"
    llm_model_critic: str = "researchcore-main"  # same model by default; override via env
    llm_temperature: float = 0.15
    llm_critic_temperature: float = 0.3
    llm_max_tokens: int = 4096
    llm_timeout_seconds: int = 300

    # --- OpenAI-compatible provider (also covers llama.cpp server) ---
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""       # required when llm_provider="openai"
    openai_model: str = "gpt-4.1-mini"    # default: fast + cheap; override to gpt-5 / gpt-4o for deeper runs
    # Client-side rate limits. Defaults match OpenAI tier-1 for gpt-4.1-mini;
    # raise or lower to match your project's actual quotas at
    # platform.openai.com/settings/organization/limits.
    # Set to 0 to disable that dimension (use when no quota applies).
    openai_rpm_limit: int = 500
    openai_tpm_limit: int = 200_000
    openai_tpd_limit: int = 2_000_000
    # Retries for transient HTTP failures (429 and — empirically — 403
    # "model_not_found" during burst). Permanent 401/config errors still
    # fail fast via LLMAuthError / LLMConfigError without retries.
    openai_max_retries: int = 3
    openai_retry_base_delay_s: float = 2.0

    # --- llama.cpp server (OpenAI-compatible endpoint on local host) ---
    llama_cpp_base_url: str = "http://localhost:8080/v1"
    llama_cpp_api_key: str = "sk-no-key-required"  # llama.cpp ignores key by default
    llama_cpp_model: str = "local-model"            # whatever name server reports

    # --- API auth (frontend → agent) ---
    api_token: str = ""            # Bearer token to protect the API; empty = no auth

    # --- Budget ---
    default_deadline_minutes: int = 40
    max_retries_per_branch: int = 3
    max_active_hypotheses: int = 5
    summarize_every_n_steps: int = 4

    # --- Critic ---
    # Main-loop critic is OFF by default. Enable per-run via CLI flag or API payload.
    # Historical reason: 7B local models returned placeholder JSON (score=0/100)
    # and looped CRITIC → EVIDENCE_GATHERING indefinitely. With a capable provider
    # (OpenAI, larger local model) the critic can be turned on safely.
    critic_enabled_default: bool = False
    critic_max_iterations: int = 2   # max critic→fix cycles before forcing finalize

    # --- Query routing ---
    routing_enabled: bool = True
    simple_max_evidence_steps: int = 5
    moderate_max_evidence_steps: int = 12

    # --- Recovery / anti-stuck limits ---
    max_parse_failures: int = 3
    max_tool_failures: int = 3
    max_evidence_steps: int = 20
    max_phase_steps: int = 25
    max_analysis_steps: int = 5
    max_synthesize_steps: int = 4
    stale_goal_threshold: int = 2

    # --- Database ---
    database_url: str = "sqlite+aiosqlite:///./data/researchcore.db"

    # --- Serper (Google Search API) ---
    # Secret — must be provided via env (RC_SERPER_API_KEY).
    serper_api_key: str = ""
    serper_base_url: str = "https://google.serper.dev/search"
    search_top_k: int = 5
    search_default_gl: str = ""   # ISO 3166-1 alpha-2; empty = auto-detect
    search_default_hl: str = ""   # ISO 639-1; empty = auto-detect

    # --- Zyte (Web Content Extraction API) ---
    # Secret — must be provided via env (RC_ZYTE_API_KEY).
    zyte_api_key: str = ""
    zyte_base_url: str = "https://api.zyte.com/v1/extract"
    zyte_timeout_seconds: int = 45

    # --- Kroki (Diagram Generation) ---
    kroki_base_url: str = "http://localhost:8000"

    # --- Finalize ---
    finalize_timeout_seconds: int = 1800
    finalize_max_evidence_chars: int = 40000
    finalize_max_tokens: int = 16384
    finalize_min_length_technical: int = 3000
    finalize_min_length_general: int = 2000
    finalize_num_ctx: int = 32768
    finalize_chunk_threshold: int = 15

    # --- Fast mode ---
    fast_max_tokens: int = 16384
    fast_num_ctx: int = 32768

    # --- Completeness Validator ---
    max_validation_iterations: int = 3
    validation_min_completeness: float = 0.7

    # --- Sectional finalization ---
    sectional_finalize_enabled: bool = True
    sectional_max_sections: int = 8
    sectional_min_sections: int = 3
    sectional_section_max_tokens: int = 2048
    sectional_section_num_ctx: int = 12288
    sectional_outline_max_tokens: int = 2048
    sectional_outline_num_ctx: int = 12288
    sectional_evidence_per_section: int = 8
    sectional_fallback_to_two_phase: bool = True
    context_last_tool_result_max_chars: int = 4000

    # --- Session limits ---
    max_deep_sessions: int = 2
    max_fast_sessions: int = 5

    # --- Python Sandbox ---
    sandbox_image: str = "researchcore-sandbox:latest"
    sandbox_memory_limit: str = "512m"
    sandbox_cpu_limit: float = 1.0
    sandbox_timeout_seconds: int = 60

    # --- Storage ---
    artifacts_dir: str = "./artifacts"

    # --- Logging ---
    log_level: str = "INFO"
    log_format: str = "json"  # "json" or "console"

    # --- Degradation thresholds ---
    degradation_wide_search: float = 0.50
    degradation_gap_closing: float = 0.20
    degradation_strongest_only: float = 0.05

    # --- Step timeouts (seconds) ---
    step_timeout_web_fetch: int = 25
    step_timeout_python_exec: int = 60
    step_timeout_llm_turn: int = 120
    branch_timeout_minutes: int = 7

    # --- Phase-tool matrix ---
    phase_tools: dict[str, list[str]] = {
        "INTAKE": [],
        "PLAN": ["notes_write"],
        "EVIDENCE_GATHERING": [
            "web_search", "web_fetch", "pdf_read", "python_exec",
            "diagram_gen", "evidence_write", "notes_write", "notes_read",
        ],
        "ANALYSIS": ["python_exec", "diagram_gen", "evidence_write", "notes_write", "notes_read"],
        "VERIFY": ["web_search", "web_fetch", "pdf_read", "evidence_write", "notes_read"],
        "SYNTHESIZE": ["notes_read", "evidence_write"],
        "CRITIC": ["notes_read"],
        "VALIDATE": ["python_exec", "diagram_gen", "web_search", "web_fetch", "evidence_write", "notes_read"],
        "FINALIZE": ["notes_read"],
        "TIMEOUT_FINALIZE": ["notes_read"],
    }

    # --- Parallelism ---
    parallel_searches: int = 3
    parallel_fetches: int = 4
    parallel_llm_calls: int = 1   # concurrent LLM inference; 1 for single GPU

    @property
    def artifacts_path(self) -> Path:
        return Path(self.artifacts_dir)


settings = Settings()
