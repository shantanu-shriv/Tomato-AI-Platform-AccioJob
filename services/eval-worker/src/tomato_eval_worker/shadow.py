import asyncio
import logging
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx
from redis.exceptions import RedisError, ResponseError
from tomato_shared.config import get_settings
from tomato_shared.database import get_session_factory
from tomato_shared.embeddings import cosine_similarity, embed_text
from tomato_shared.models import ShadowComparison
from tomato_shared.pii import redact_pii_text
from tomato_shared.pricing import calculate_cost_inr
from tomato_shared.redis_client import GROUP_SHADOW, STREAM_SHADOW, get_redis
from tomato_shared.schemas import ShadowJobEvent

from tomato_eval_worker.runner import _ensure_internal_eval_api_key, get_eval_http_client

logger = logging.getLogger("tomato.eval_worker.shadow")


@dataclass
class ShadowCallResult:
    output_text: str
    latency_ms: float
    cost_inr: float
    status_code: int
    error: str | None = None


ShadowInvoker = Callable[[ShadowJobEvent], Awaitable[ShadowCallResult]]


class GatewayShadowInvoker:
    """Executes shadow traffic calls against the candidate model through Tomato Gateway."""

    def __init__(
        self,
        gateway_url: str | None = None,
        api_key: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.gateway_url = (gateway_url or get_settings().gateway_url).rstrip("/")
        self.api_key = api_key
        self._external_client = http_client

    async def __call__(self, job: ShadowJobEvent) -> ShadowCallResult:
        if not self.api_key:
            self.api_key = await _ensure_internal_eval_api_key()

        settings = get_settings()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "X-Tomato-Provider": job.shadow_provider,
            "X-Tomato-Cache-Bypass": "true",
            "X-Tomato-Shadow": "true",
            "X-Tomato-Trace-Id": job.trace_id,
        }
        body: dict[str, Any] = {
            "model": job.shadow_model,
            "messages": job.redacted_messages,
        }
        if job.temperature is not None:
            body["temperature"] = job.temperature
        if job.max_tokens is not None:
            body["max_tokens"] = job.max_tokens
        if job.response_format is not None:
            body["response_format"] = job.response_format

        t0 = time.perf_counter()
        try:
            if self._external_client is not None:
                resp = await self._external_client.post(
                    "/v1/chat/completions",
                    headers=headers,
                    json=body,
                    timeout=60.0,
                )
            else:
                client = get_eval_http_client()
                resp = await client.post(
                    f"{self.gateway_url}/v1/chat/completions",
                    headers=headers,
                    json=body,
                )
        except httpx.HTTPError as exc:
            return ShadowCallResult(
                output_text="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                cost_inr=0.0,
                status_code=502,
                error=str(exc),
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code != 200:
            return ShadowCallResult(
                output_text="",
                latency_ms=elapsed_ms,
                cost_inr=0.0,
                status_code=resp.status_code,
                error=resp.text[:300],
            )

        data = resp.json()
        choices = data.get("choices") or []
        content = ""
        if choices and isinstance(choices[0].get("message"), dict):
            content = str(choices[0]["message"].get("content") or "")

        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        cost_hdr = resp.headers.get("x-tomato-cost-inr")
        cost_inr = (
            float(cost_hdr)
            if cost_hdr is not None
            else calculate_cost_inr(
                job.shadow_provider, job.shadow_model, p_tok, c_tok, settings.usd_to_inr_rate
            )
        )
        return ShadowCallResult(
            output_text=content,
            latency_ms=elapsed_ms,
            cost_inr=round(cost_inr, 6),
            status_code=200,
        )


class ShadowConsumer:
    """
    Async Shadow Traffic (G3) consumer reading `tomato:shadow` Redis Stream,
    replaying sampled traffic to the candidate model, computing latency/cost deltas
    and semantic agreement, and storing ShadowComparison rows in Postgres.
    """

    def __init__(
        self,
        stream_name: str = STREAM_SHADOW,
        group_name: str = GROUP_SHADOW,
        consumer_name: str | None = None,
        invoker: ShadowInvoker | None = None,
        max_concurrency: int = 4,
    ) -> None:
        self.stream_name = stream_name
        self.group_name = group_name
        self.consumer_name = consumer_name or f"shadow-worker-{socket.gethostname()}"
        self.invoker = invoker or GatewayShadowInvoker()
        self.max_concurrency = max_concurrency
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

    async def process_job(self, job: ShadowJobEvent) -> ShadowComparison:
        res = await self.invoker(job)

        sim: float | None = None
        if res.status_code == 200 and job.primary_response_text.strip() and res.output_text.strip():
            v_primary = await embed_text(job.primary_response_text)
            v_shadow = await embed_text(res.output_text)
            sim = round(max(0.0, min(1.0, cosine_similarity(v_primary, v_shadow))), 4)

        safe_primary, _ = redact_pii_text(job.primary_response_text)
        safe_shadow, _ = redact_pii_text(res.output_text)

        record = ShadowComparison(
            trace_id=job.trace_id,
            team_id=job.team_id,
            primary_provider=job.primary_provider,
            primary_model=job.primary_model,
            primary_latency_ms=round(job.primary_latency_ms, 2),
            primary_cost_inr=round(job.primary_cost_inr, 6),
            primary_status_code=job.primary_status_code,
            shadow_provider=job.shadow_provider,
            shadow_model=job.shadow_model,
            shadow_latency_ms=round(res.latency_ms, 2),
            shadow_cost_inr=round(res.cost_inr, 6),
            shadow_status_code=res.status_code,
            semantic_similarity=sim,
            latency_delta_ms=round(res.latency_ms - job.primary_latency_ms, 2),
            cost_delta_inr=round(res.cost_inr - job.primary_cost_inr, 6),
            primary_preview=safe_primary[:400],
            shadow_preview=safe_shadow[:400],
            error=res.error[:400] if res.error else None,
        )
        async with get_session_factory()() as session:
            session.add(record)
            await session.commit()
        return record

    async def consume_once(self, batch_size: int = 10, block_ms: int = 250) -> int:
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

        sem = asyncio.Semaphore(self.max_concurrency)

        async def _handle_message(msg_id: str, fields: dict[str, Any]) -> int:
            raw = fields.get("payload")
            count = 0
            if raw:
                try:
                    job = ShadowJobEvent.model_validate_json(raw)
                    async with sem:
                        await self.process_job(job)
                    count = 1
                except Exception:
                    logger.exception("Shadow job %s failed", msg_id)
            await redis.xack(self.stream_name, self.group_name, msg_id)
            return count

        coros = [
            _handle_message(msg_id, fields)
            for _stream, messages in entries
            for msg_id, fields in messages
        ]
        results = await asyncio.gather(*coros)
        return sum(results)

    async def run_forever(self, stop_event: asyncio.Event | None = None) -> None:
        logger.info("ShadowConsumer started (stream=%s, group=%s)", self.stream_name, self.group_name)
        while stop_event is None or not stop_event.is_set():
            try:
                await self.consume_once(batch_size=10, block_ms=500)
            except RedisError as exc:
                logger.warning("Redis error in shadow consumer (retrying in 1s): %s", exc)
                await asyncio.sleep(1.0)
            except Exception:
                logger.exception("Error in shadow consumer loop (retrying in 1s)")
                await asyncio.sleep(1.0)
