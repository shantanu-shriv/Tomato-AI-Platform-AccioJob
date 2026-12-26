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
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.raw_body = raw_body
        self.retry_after_seconds = retry_after_seconds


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


def parse_retry_after_seconds(headers: httpx.Headers | dict[str, str] | None) -> float | None:
    """Parse numeric Retry-After header seconds if present and valid."""
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    try:
        val = float(str(raw).strip())
        return val if val >= 0 else None
    except ValueError:
        return None


def build_provider_timeout(read_seconds: float) -> httpx.Timeout:
    """Structured httpx timeout: fast 5s connect/pool failure while allowing full LLM read time."""
    read = max(0.5, float(read_seconds))
    return httpx.Timeout(
        connect=min(5.0, read),
        read=read,
        write=min(15.0, read),
        pool=min(5.0, read),
    )
