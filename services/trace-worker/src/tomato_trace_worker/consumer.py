import asyncio
import logging
import socket

from redis.exceptions import RedisError, ResponseError
from tomato_shared.database import get_session_factory
from tomato_shared.models import TraceRecord
from tomato_shared.pii import redact_pii_text
from tomato_shared.redis_client import GROUP_TRACES, STREAM_TRACES, get_redis
from tomato_shared.schemas import TraceEvent

logger = logging.getLogger("tomato.trace_worker")


def _safe_str(val: str | None) -> str | None:
    if not val:
        return None
    redacted, _ = redact_pii_text(val)
    return redacted


def _event_to_record(event: TraceEvent) -> TraceRecord:
    return TraceRecord(
        trace_id=event.trace_id,
        request_id=event.request_id,
        created_at=event.created_at,
        team_id=event.team_id,
        api_key_id=event.api_key_id,
        route=event.route,
        routing_policy=event.routing_policy,
        requested_model=event.requested_model,
        resolved_model=event.resolved_model,
        provider=event.provider,
        prompt_tokens=event.prompt_tokens,
        completion_tokens=event.completion_tokens,
        total_tokens=event.total_tokens,
        cost_inr=event.cost_inr,
        latency_ms=event.latency_ms,
        provider_latency_ms=event.provider_latency_ms,
        gateway_overhead_ms=event.gateway_overhead_ms,
        status_code=event.status_code,
        error_type=event.error_type,
        error_message=_safe_str(event.error_message),
        is_stream=event.is_stream,
        cache_hit=event.cache_hit,
        cache_similarity=event.cache_similarity,
        fallback_used=event.fallback_used,
        failed_providers=list(event.failed_providers or []),
        pii_redacted_types=list(event.pii_redacted_types or []),
        guardrail_blocked=event.guardrail_blocked,
        blocked_topic=event.blocked_topic,
        repair_retry_used=event.repair_retry_used,
        repair_succeeded=event.repair_succeeded,
        prompt_name=event.prompt_name,
        prompt_version=event.prompt_version,
        is_shadow=event.is_shadow,
        ab_experiment_id=event.ab_experiment_id,
        ab_variant=event.ab_variant,
        request_preview=_safe_str(event.request_preview),
        response_preview=_safe_str(event.response_preview),
        tool_calls_count=event.tool_calls_count,
    )


class TraceConsumer:
    """
    Dedicated Redis Streams consumer group worker:
    reads TraceEvents in batches from `tomato:traces`, bulk-inserts them into Postgres,
    and acknowledges them via XACK. Completely decoupled from the Gateway hot path.
    """

    def __init__(
        self,
        stream_name: str = STREAM_TRACES,
        group_name: str = GROUP_TRACES,
        consumer_name: str | None = None,
    ) -> None:
        self.stream_name = stream_name
        self.group_name = group_name
        self.consumer_name = consumer_name or f"worker-{socket.gethostname()}"
        self._group_ready = False

    async def ensure_group(self) -> None:
        if self._group_ready:
            return
        redis = get_redis()
        try:
            await redis.xgroup_create(
                name=self.stream_name,
                groupname=self.group_name,
                id="0",
                mkstream=True,
            )
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise
        self._group_ready = True

    async def consume_once(self, batch_size: int = 50, block_ms: int = 250) -> int:
        """
        Read up to `batch_size` unread messages, bulk-insert into Postgres, and XACK.
        Returns number of persisted TraceRecords.
        """
        await self.ensure_group()
        redis = get_redis()

        try:
            entries = await redis.xreadgroup(
                groupname=self.group_name,
                consumername=self.consumer_name,
                streams={self.stream_name: ">"},
                count=batch_size,
                block=block_ms,
            )
        except ResponseError as exc:
            if "NOGROUP" in str(exc):
                self._group_ready = False
                await self.ensure_group()
                return 0
            raise

        if not entries:
            return 0

        records: list[TraceRecord] = []
        ack_ids: list[str] = []

        for _stream, messages in entries:
            for msg_id, fields in messages:
                ack_ids.append(msg_id)
                raw_payload = fields.get("payload")
                if not raw_payload:
                    continue
                try:
                    event = TraceEvent.model_validate_json(raw_payload)
                    records.append(_event_to_record(event))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Skipping malformed trace message %s: %s", msg_id, exc)

        if records:
            async with get_session_factory()() as session:
                session.add_all(records)
                await session.commit()

        if ack_ids:
            await redis.xack(self.stream_name, self.group_name, *ack_ids)

        return len(records)

    async def drain(self, batch_size: int = 100, max_batches: int = 20) -> int:
        """Drain all currently queued trace events into Postgres (non-blocking)."""
        total = 0
        for _ in range(max_batches):
            count = await self.consume_once(batch_size=batch_size, block_ms=50)
            total += count
            if count < batch_size:
                break
        return total

    async def run_forever(self, stop_event: asyncio.Event | None = None) -> None:
        logger.info(
            "TraceConsumer started (stream=%s, group=%s, consumer=%s)",
            self.stream_name,
            self.group_name,
            self.consumer_name,
        )
        while stop_event is None or not stop_event.is_set():
            try:
                written = await self.consume_once(batch_size=50, block_ms=500)
                if written:
                    logger.info("Persisted batch of %d traces", written)
            except RedisError as exc:
                logger.warning("Redis error in trace worker (retrying in 1s): %s", exc)
                await asyncio.sleep(1.0)
            except Exception:
                logger.exception("Error in trace worker loop (retrying in 1s)")
                await asyncio.sleep(1.0)
