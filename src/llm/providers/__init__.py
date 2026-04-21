"""Concrete LLM provider adapters.

Each adapter implements ``src.llm.provider.LLMProvider``.
Select one via ``src.llm.factory.build_llm_provider``.
"""

from src.llm.providers.ollama import OllamaProvider
from src.llm.providers.openai_compatible import OpenAICompatibleProvider

__all__ = ["OllamaProvider", "OpenAICompatibleProvider"]
