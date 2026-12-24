import asyncio
import logging
from typing import Any

from redis.exceptions import RedisError
from tomato_shared.pii import redact_pii_text
from tomato_shared.redis_client import STREAM_TRACES, get_redis
from tomato_shared.schemas import TraceEvent

logger = logging.getLogger("tomato.tracing.publisher")

_trace_tasks: set[asyncio.Task] = set()
MAX_PREVIEW_CHARS = 400
MAX_STREAM_LEN = 50_000


def make_safe_preview(text: str | None, max_chars: int = MAX_PREVIEW_CHARS) -> str | None:
    if not text:
        return None
    redacted, _ = redact_pii_text(text)
    cleaned = " ".join(redacted.split())
    return cleaned[:max_chars]


def extract_request_preview(messages: list[dict[str, Any]]) -> str | None:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return make_safe_preview(content)
            if isinstance(content, list):
                joined = " ".join(
                    str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("text")
                )
                if joined.strip():
                    return make_safe_preview(joined)
    if messages:
        content = messages[-1].get("content")
        if isinstance(content, str):
            return make_safe_preview(content)
    return None


async def _push_trace_to_stream(event: TraceEvent) -> None:
    """Push serialized, PII-redacted TraceEvent to Redis Stream with strict timeout guard."""
    try:
        # Defense-in-depth: guarantee zero raw PII ever enters Redis Stream or trace DB
        safe_event = event.model_copy(
            update={
                "request_preview": make_safe_preview(event.request_preview),
                "response_preview": make_safe_preview(event.response_preview),
                "error_message": make_safe_preview(event.error_message, max_chars=500),
            }
        )
        redis = get_redis()
        await asyncio.wait_for(
            redis.xadd(
                STREAM_TRACES,
                {"payload": safe_event.model_dump_json()},
                maxlen=MAX_STREAM_LEN,
                approximate=True,
            ),
            timeout=0.5,
        )
    except (RedisError, TimeoutError) as exc:
        logger.debug("Non-blocking trace publish dropped (never blocks request): %s", exc)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unexpected trace publish drop: %s", exc)


def publish_trace_async(event: TraceEvent) -> None:
    """
    Fire-and-forget trace emission onto Redis Stream `tomato:traces`.
    Never awaits network I/O on the Gateway hot path.
    """
    try:
        task = asyncio.create_task(_push_trace_to_stream(event))
    except RuntimeError:
        return
    _trace_tasks.add(task)
    task.add_done_callback(_trace_tasks.discard)


async def flush_trace_publish_tasks() -> None:
    """Await pending fire-and-forget XADD tasks (used on shutdown and in tests)."""
    if _trace_tasks:
        await asyncio.gather(*list(_trace_tasks), return_exceptions=True)
