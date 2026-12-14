"""Model providers."""

import os

from llm_bench.config import Config
from llm_bench.providers.anthropic import AnthropicProvider
from llm_bench.providers.base import Provider, ProviderError, ProviderResult
from llm_bench.providers.ollama import OllamaProvider

__all__ = ["Provider", "ProviderError", "ProviderResult", "build_provider", "has_anthropic_key"]

DEFAULT_OLLAMA_URL = "http://localhost:11434"


def has_anthropic_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())


def build_provider(name: str, config: Config) -> Provider:
    if name == "ollama":
        url = os.environ.get("OLLAMA_URL", "").strip() or DEFAULT_OLLAMA_URL
        return OllamaProvider(url, config.timeout_seconds, config.max_tokens)
    if name == "anthropic":
        return AnthropicProvider(config.timeout_seconds, config.max_tokens)
    raise ValueError(f"unknown provider {name!r}")
