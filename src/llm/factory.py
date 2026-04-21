"""Construct the configured LLM provider from Settings.

This is the single place that knows which concrete adapter to instantiate.
Application code depends only on the ``LLMProvider`` Protocol — swap the
backend by changing ``RC_LLM_PROVIDER`` in the environment.
"""

from __future__ import annotations

from config.settings import Settings, settings as default_settings
from src.llm.provider import LLMConfigError, LLMProvider
from src.llm.providers.ollama import OllamaProvider
from src.llm.providers.openai_compatible import OpenAICompatibleProvider


def build_llm_provider(cfg: Settings | None = None) -> LLMProvider:
    """Build the LLM provider chosen by ``cfg.llm_provider``.

    Raises:
        LLMConfigError: when required credentials are missing.
        ValueError: when ``llm_provider`` is unknown.
    """
    cfg = cfg or default_settings
    kind = cfg.llm_provider.lower()

    if kind == "ollama":
        return OllamaProvider(
            base_url=cfg.llm_base_url,
            model=cfg.llm_model_main,
            api_token=cfg.llm_api_token,
            verify_ssl=cfg.llm_verify_ssl,
            timeout_s=cfg.llm_timeout_seconds,
            parallel_calls=cfg.parallel_llm_calls,
        )

    if kind == "openai":
        if not cfg.openai_api_key:
            raise LLMConfigError(
                "RC_LLM_PROVIDER=openai requires RC_OPENAI_API_KEY to be set"
            )
        return OpenAICompatibleProvider(
            base_url=cfg.openai_base_url,
            model=cfg.openai_model,
            api_key=cfg.openai_api_key,
            name="openai",
            timeout_s=cfg.llm_timeout_seconds,
            require_key=True,
            rpm_limit=cfg.openai_rpm_limit,
            tpm_limit=cfg.openai_tpm_limit,
            tpd_limit=cfg.openai_tpd_limit,
            max_retries=cfg.openai_max_retries,
            retry_base_delay_s=cfg.openai_retry_base_delay_s,
        )

    if kind == "llama_cpp":
        # llama.cpp server usually accepts any key (even "sk-no-key-required")
        # and has no project-level quotas — so the limiter is disabled (caps=0).
        # Retries still apply for transient 5xx from the local server.
        return OpenAICompatibleProvider(
            base_url=cfg.llama_cpp_base_url,
            model=cfg.llama_cpp_model,
            api_key=cfg.llama_cpp_api_key or "sk-no-key-required",
            name="llama_cpp",
            timeout_s=cfg.llm_timeout_seconds,
            require_key=False,
            rpm_limit=0,
            tpm_limit=0,
            tpd_limit=0,
            max_retries=cfg.openai_max_retries,
            retry_base_delay_s=cfg.openai_retry_base_delay_s,
        )

    raise ValueError(
        f"Unknown RC_LLM_PROVIDER={cfg.llm_provider!r}; "
        f"expected one of: ollama, openai, llama_cpp"
    )
