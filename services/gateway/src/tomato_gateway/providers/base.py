from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx


class ProviderError(Exception):
    """Normalized upstream LLM provider error."""

    def __init__(
        self,
        provider: str,
        message: str,
        status_code: int = 502,
        retryable: bool = True,
        raw_body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.raw_body = raw_body


@dataclass
class ProviderCompletionResult:
    provider: str
    model: str
    response_json: dict[str, Any]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    provider_latency_ms: float
    tool_calls_count: int = 0
    response_text: str = ""


@dataclass
class ProviderStreamSession:
    """
    Represents an established (HTTP 200) upstream SSE stream.
    Metadata fields are populated as chunks flow through `chunks`.
    """

    provider: str
    model: str
    chunks: AsyncIterator[str]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    ttft_ms: float = 0.0
    provider_latency_ms: float = 0.0
    tool_calls_count: int = 0
    collected_text_parts: list[str] = field(default_factory=list)
    completed: bool = False

    @property
    def response_text(self) -> str:
        return "".join(self.collected_text_parts)


class BaseProviderAdapter(ABC):
    """Pluggable provider adapter normalizing requests, SSE streams, and tool calls."""

    name: str

    def __init__(self, client: httpx.AsyncClient, timeout_seconds: float = 30.0) -> None:
        self.client = client
        self.timeout_seconds = timeout_seconds

    @abstractmethod
    async def chat_completion(
        self,
        model: str,
        payload: dict[str, Any],
    ) -> ProviderCompletionResult:
        """Execute a non-streaming chat completion request."""

    @abstractmethod
    async def chat_completion_stream(
        self,
        model: str,
        payload: dict[str, Any],
    ) -> ProviderStreamSession:
        """
        Establish an upstream streaming connection, verify HTTP 200 before returning,
        and expose normalized OpenAI SSE lines (`data: {...}\\n\\n`).
        """


def is_retryable_status(status_code: int) -> bool:
    return status_code in (408, 429) or status_code >= 500
