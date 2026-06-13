"""LLM provider backends."""

from nexus.providers.base import LLMProvider

__all__ = ["LLMProvider", "AnthropicProvider", "OpenAIProvider"]


def __getattr__(name: str):
    # Lazy import so importing the package doesn't require every SDK installed.
    if name == "AnthropicProvider":
        from nexus.providers.anthropic import AnthropicProvider

        return AnthropicProvider
    if name == "OpenAIProvider":
        from nexus.providers.openai import OpenAIProvider

        return OpenAIProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
