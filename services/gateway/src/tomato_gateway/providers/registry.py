from tomato_shared.config import Settings, get_settings

from tomato_gateway.providers.anthropic_adapter import AnthropicAdapter
from tomato_gateway.providers.base import BaseProviderAdapter
from tomato_gateway.providers.http_pool import get_http_client
from tomato_gateway.providers.mock_adapter import MockProviderAdapter
from tomato_gateway.providers.openai_compat import OpenAICompatAdapter


class ProviderRegistry:
    """Holds instantiated adapters for all providers configured in Settings."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._adapters: dict[str, BaseProviderAdapter] = {}
        self._build()

    def _build(self) -> None:
        client = get_http_client()
        timeout = self.settings.provider_timeout_seconds
        s = self.settings

        if s.groq_api_key.strip():
            self._adapters["groq"] = OpenAICompatAdapter(
                name="groq",
                api_key=s.groq_api_key.strip(),
                base_url=s.groq_base_url,
                client=client,
                timeout_seconds=timeout,
                translate_max_completion_tokens=True,
            )

        if s.gemini_api_key.strip():
            self._adapters["gemini"] = OpenAICompatAdapter(
                name="gemini",
                api_key=s.gemini_api_key.strip(),
                base_url=s.gemini_base_url,
                client=client,
                timeout_seconds=timeout,
                translate_max_completion_tokens=True,
            )

        if s.openai_api_key.strip():
            self._adapters["openai"] = OpenAICompatAdapter(
                name="openai",
                api_key=s.openai_api_key.strip(),
                base_url=s.openai_base_url,
                client=client,
                timeout_seconds=timeout,
            )

        if s.anthropic_api_key.strip():
            self._adapters["anthropic"] = AnthropicAdapter(
                api_key=s.anthropic_api_key.strip(),
                base_url=s.anthropic_base_url,
                client=client,
                timeout_seconds=timeout,
            )

        if s.openrouter_api_key.strip():
            self._adapters["openrouter"] = OpenAICompatAdapter(
                name="openrouter",
                api_key=s.openrouter_api_key.strip(),
                base_url=s.openrouter_base_url,
                client=client,
                timeout_seconds=timeout,
                extra_headers={
                    "HTTP-Referer": "https://tomato-ai.internal",
                    "X-Title": "Tomato AI Platform",
                },
                translate_max_completion_tokens=True,
            )

        if s.enable_mock_provider:
            self._adapters["mock"] = MockProviderAdapter(
                client=client,
                name="mock",
                timeout_seconds=timeout,
            )

    def get(self, provider_name: str) -> BaseProviderAdapter | None:
        return self._adapters.get(provider_name)

    def provider_names(self) -> list[str]:
        return list(self._adapters.keys())

    def register(self, name: str, adapter: BaseProviderAdapter) -> None:
        self._adapters[name] = adapter


_registry: ProviderRegistry | None = None


def get_provider_registry() -> ProviderRegistry:
    global _registry
    if _registry is None:
        _registry = ProviderRegistry()
    return _registry


def reset_provider_registry(settings: Settings | None = None) -> ProviderRegistry:
    global _registry
    _registry = ProviderRegistry(settings=settings)
    return _registry
