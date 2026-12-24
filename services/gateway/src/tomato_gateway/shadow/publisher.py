import asyncio
import logging
import random
from typing import Any

from redis.exceptions import RedisError
from tomato_shared.pii import redact_pii_text
from tomato_shared.redis_client import STREAM_SHADOW, get_redis
from tomato_shared.schemas import KeyAuthContext, ShadowJobEvent

logger = logging.getLogger("tomato.shadow.publisher")

_shadow_tasks: set[asyncio.Task] = set()
MAX_SHADOW_STREAM_LEN = 10_000


def should_sample_shadow(
    auth_ctx: KeyAuthContext,
    primary_provider: str,
    primary_model: str,
    is_shadow_request: bool,
    has_tools: bool = False,
) -> bool:
    if is_shadow_request or has_tools:
        return False
    if not auth_ctx.shadow_enabled:
        return False
    if not auth_ctx.shadow_provider or not auth_ctx.shadow_model:
        return False
    if auth_ctx.shadow_sample_rate <= 0.0:
        return False
    if (
        auth_ctx.shadow_provider == primary_provider
        and auth_ctx.shadow_model == primary_model
    ):
        return False
    return random.random() < min(1.0, auth_ctx.shadow_sample_rate)


async def _xadd_shadow(event: ShadowJobEvent) -> None:
    try:
        safe_primary_text, _ = redact_pii_text(event.primary_response_text)
        safe_event = event.model_copy(
            update={"primary_response_text": safe_primary_text[:4000]}
        )
        redis = get_redis()
        await asyncio.wait_for(
            redis.xadd(
                STREAM_SHADOW,
                {"payload": safe_event.model_dump_json()},
                maxlen=MAX_SHADOW_STREAM_LEN,
                approximate=True,
            ),
            timeout=0.5,
        )
    except (RedisError, TimeoutError) as exc:
        logger.debug("Non-blocking shadow publish skipped: %s", exc)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unexpected shadow publish error: %s", exc)


def publish_shadow_async(
    auth_ctx: KeyAuthContext,
    trace_id: str,
    primary_provider: str,
    primary_model: str,
    primary_latency_ms: float,
    primary_cost_inr: float,
    primary_response_text: str,
    primary_status_code: int,
    redacted_messages: list[dict[str, Any]],
    is_shadow_request: bool = False,
    has_tools: bool = False,
    temperature: float | None = None,
    max_tokens: int | None = None,
    response_format: dict[str, Any] | None = None,
) -> bool:
    """
    Sample and enqueue an async shadow traffic job onto `tomato:shadow`.
    Returns True if sampled & scheduled, False otherwise. Never blocks hot path.
    """
    if not should_sample_shadow(
        auth_ctx=auth_ctx,
        primary_provider=primary_provider,
        primary_model=primary_model,
        is_shadow_request=is_shadow_request,
        has_tools=has_tools,
    ):
        return False

    event = ShadowJobEvent(
        trace_id=trace_id,
        team_id=auth_ctx.team_id,
        primary_provider=primary_provider,
        primary_model=primary_model,
        primary_latency_ms=primary_latency_ms,
        primary_cost_inr=primary_cost_inr,
        primary_response_text=primary_response_text,
        primary_status_code=primary_status_code,
        shadow_provider=auth_ctx.shadow_provider or "",
        shadow_model=auth_ctx.shadow_model or "",
        redacted_messages=redacted_messages,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=response_format,
    )
    try:
        task = asyncio.create_task(_xadd_shadow(event))
    except RuntimeError:
        return False
    _shadow_tasks.add(task)
    task.add_done_callback(_shadow_tasks.discard)
    return True


async def flush_shadow_publish_tasks() -> None:
    if _shadow_tasks:
        await asyncio.gather(*list(_shadow_tasks), return_exceptions=True)
