import asyncio
import logging
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx
from redis.exceptions import RedisError, ResponseError
from sqlalchemy import select
from tomato_shared.auth import build_auth_context, cache_key_context, generate_api_key
from tomato_shared.config import get_settings
from tomato_shared.database import get_session_factory
from tomato_shared.models import (
    APIKey,
    EvalDataset,
    EvalResult,
    EvalRun,
    Prompt,
    PromptVersion,
    Team,
    utcnow,
)
from tomato_shared.pricing import calculate_cost_inr
from tomato_shared.prompts import render_prompt_template
from tomato_shared.redis_client import GROUP_EVALS, STREAM_EVALS, get_redis
from tomato_shared.schemas import EvalJobEvent

from tomato_eval_worker.scorer import score_eval_output

logger = logging.getLogger("tomato.eval_worker.runner")

_eval_api_key_lock = asyncio.Lock()
_cached_eval_api_key: str | None = None
_eval_http_client: httpx.AsyncClient | None = None


def get_eval_http_client() -> httpx.AsyncClient:
    """Return a shared persistent HTTP connection pool for eval & shadow gateway calls."""
    global _eval_http_client
    if _eval_http_client is None or _eval_http_client.is_closed:
        _eval_http_client = httpx.AsyncClient(
            timeout=60.0,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
    return _eval_http_client


async def close_eval_http_client() -> None:
    global _eval_http_client
    if _eval_http_client is not None and not _eval_http_client.is_closed:
        await _eval_http_client.aclose()
    _eval_http_client = None


@dataclass
class EvalCallResponse:
    output_text: str
    latency_ms: float
    cost_inr: float
    prompt_tokens: int
    completion_tokens: int
    error: str | None = None


EvalInvoker = Callable[
    [str, str, list[dict[str, Any]], str, int],
    Awaitable[EvalCallResponse],
]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 2)


async def _ensure_internal_eval_api_key() -> str:
    """Provision or fetch a dedicated internal team + API key once under an async lock."""
    global _cached_eval_api_key
    if _cached_eval_api_key:
        return _cached_eval_api_key

    async with _eval_api_key_lock:
        if _cached_eval_api_key:
            return _cached_eval_api_key
        async with get_session_factory()() as session:
            team = (
                await session.execute(select(Team).where(Team.name == "_tomato_eval_runner"))
            ).scalar_one_or_none()
            if team is None:
                team = Team(
                    name="_tomato_eval_runner",
                    routing_policy="cheapest",
                    budget_inr=100_000.0,
                    token_budget=100_000_000,
                    cache_enabled=False,
                )
                session.add(team)
                await session.flush()

            raw_key, key_prefix, key_hash = generate_api_key()
            api_key = APIKey(
                team_id=team.id,
                name="eval-runner-session",
                key_prefix=key_prefix,
                key_hash=key_hash,
                rpm_limit=600,
                is_active=True,
            )
            session.add(api_key)
            await session.commit()
            await session.refresh(team)
            await session.refresh(api_key)
            await cache_key_context(get_redis(), key_hash, build_auth_context(team, api_key))
            _cached_eval_api_key = raw_key
            return raw_key


class GatewayEvalInvoker:
    """Invokes the Tomato Gateway HTTP API (or an ASGI test client) for each eval sample."""

    def __init__(
        self,
        gateway_url: str | None = None,
        api_key: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.gateway_url = (gateway_url or get_settings().gateway_url).rstrip("/")
        self.api_key = api_key
        self._external_client = http_client

    async def __call__(
        self,
        provider: str,
        model: str,
        messages: list[dict[str, Any]],
        prompt_name: str,
        prompt_version: int,
    ) -> EvalCallResponse:
        if not self.api_key:
            self.api_key = await _ensure_internal_eval_api_key()

        settings = get_settings()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "X-Tomato-Provider": provider,
            "X-Tomato-Cache-Bypass": "true",
            "X-Tomato-Prompt-Version": str(prompt_version),
        }
        body = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 512,
        }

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
            return EvalCallResponse(
                output_text="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                cost_inr=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                error=str(exc),
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code != 200:
            return EvalCallResponse(
                output_text="",
                latency_ms=elapsed_ms,
                cost_inr=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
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
            else calculate_cost_inr(provider, model, p_tok, c_tok, settings.usd_to_inr_rate)
        )
        return EvalCallResponse(
            output_text=content,
            latency_ms=elapsed_ms,
            cost_inr=round(cost_inr, 6),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
        )


class EvalRunner:
    """
    Background eval runner consuming `tomato:evals` Redis Stream.
    Compares prompt versions (e.g. v1 vs v2) across multiple models on
    accuracy, latency (avg/p50/p95), and cost (₹).
    """

    def __init__(
        self,
        stream_name: str = STREAM_EVALS,
        group_name: str = GROUP_EVALS,
        consumer_name: str | None = None,
        invoker: EvalInvoker | None = None,
        max_concurrency: int = 6,
    ) -> None:
        self.stream_name = stream_name
        self.group_name = group_name
        self.consumer_name = consumer_name or f"eval-worker-{socket.gethostname()}"
        self.invoker = invoker or GatewayEvalInvoker()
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

    async def execute_run(self, run_id: str) -> dict[str, Any]:
        async with get_session_factory()() as session:
            run = await session.get(EvalRun, run_id)
            if run is None:
                raise ValueError(f"EvalRun '{run_id}' not found.")

            ds = await session.get(EvalDataset, run.dataset_id)
            prompt = (
                await session.execute(select(Prompt).where(Prompt.name == run.prompt_name))
            ).scalar_one_or_none()
            if ds is None or prompt is None:
                run.status = "failed"
                run.error = "Dataset or prompt not found."
                run.completed_at = utcnow()
                await session.commit()
                return {"status": "failed", "error": run.error}

            pv_rows = (
                await session.execute(
                    select(PromptVersion).where(
                        PromptVersion.prompt_id == prompt.id,
                        PromptVersion.version.in_(run.versions),
                    )
                )
            ).scalars().all()
            templates_by_version = {pv.version: pv.template for pv in pv_rows}

            run.status = "running"
            await session.commit()

            items: list[dict[str, Any]] = list(ds.items or [])
            versions: list[int] = list(run.versions or [])
            models: list[dict[str, str]] = list(run.models or [])
            prompt_name = run.prompt_name

        sem = asyncio.Semaphore(self.max_concurrency)

        async def _eval_cell(
            ver: int,
            model_spec: dict[str, str],
            idx: int,
            item: dict[str, Any],
        ) -> EvalResult:
            template = templates_by_version[ver]
            rendered = render_prompt_template(template, item.get("input_variables") or {})
            user_msg = item.get("user_message")
            if user_msg:
                messages = [
                    {"role": "system", "content": rendered},
                    {"role": "user", "content": str(user_msg)},
                ]
            else:
                messages = [{"role": "user", "content": rendered}]

            provider = model_spec["provider"]
            model_id = model_spec["model"]

            async with sem:
                call_res = await self.invoker(provider, model_id, messages, prompt_name, ver)

            if call_res.error:
                acc_score, passed = 0.0, False
            else:
                acc_score, passed = await score_eval_output(call_res.output_text, item)

            return EvalResult(
                run_id=run_id,
                item_index=idx,
                prompt_version=ver,
                provider=provider,
                model=model_id,
                rendered_prompt=rendered[:4000],
                actual_output=call_res.output_text[:4000],
                expected_output=str(item.get("expected_output") or "")[:2000],
                accuracy_score=acc_score,
                passed=passed,
                latency_ms=call_res.latency_ms,
                cost_inr=call_res.cost_inr,
                prompt_tokens=call_res.prompt_tokens,
                completion_tokens=call_res.completion_tokens,
                error=call_res.error,
            )

        tasks = [
            _eval_cell(ver, model_spec, idx, item)
            for ver in versions
            for model_spec in models
            for idx, item in enumerate(items)
        ]

        try:
            results = await asyncio.gather(*tasks)
        except Exception as exc:
            async with get_session_factory()() as session:
                run = await session.get(EvalRun, run_id)
                if run:
                    run.status = "failed"
                    run.error = str(exc)
                    run.completed_at = utcnow()
                    await session.commit()
            raise

        # Aggregate 2x2 comparison matrix
        grouped: dict[tuple[int, str, str], list[EvalResult]] = {}
        for res in results:
            grouped.setdefault((res.prompt_version, res.provider, res.model), []).append(res)

        variants: list[dict[str, Any]] = []
        for (ver, provider, model_id), group in sorted(grouped.items()):
            n = len(group)
            latencies = [float(r.latency_ms) for r in group]
            passed_count = sum(1 for r in group if r.passed)
            error_count = sum(1 for r in group if r.error)
            avg_acc = round(sum(float(r.accuracy_score) for r in group) / n, 4) if n else 0.0
            total_cost = round(sum(float(r.cost_inr) for r in group), 6)
            total_tokens = sum(int(r.prompt_tokens + r.completion_tokens) for r in group)
            variants.append(
                {
                    "prompt_version": ver,
                    "provider": provider,
                    "model": model_id,
                    "samples": n,
                    "passed_count": passed_count,
                    "pass_rate": round(passed_count / n, 4) if n else 0.0,
                    "avg_accuracy": avg_acc,
                    "avg_latency_ms": round(sum(latencies) / n, 2) if n else 0.0,
                    "p50_latency_ms": _percentile(latencies, 0.50),
                    "p95_latency_ms": _percentile(latencies, 0.95),
                    "total_cost_inr": total_cost,
                    "avg_cost_inr": round(total_cost / n, 6) if n else 0.0,
                    "total_tokens": total_tokens,
                    "error_count": error_count,
                }
            )

        winner = (
            min(
                variants,
                key=lambda v: (-v["avg_accuracy"], v["avg_cost_inr"], v["avg_latency_ms"]),
            )
            if variants
            else None
        )
        summary = {
            "total_evaluations": len(results),
            "dataset_size": len(items),
            "variants": variants,
            "winner": winner,
        }

        async with get_session_factory()() as session:
            session.add_all(results)
            run = await session.get(EvalRun, run_id)
            if run:
                run.status = "completed"
                run.summary = summary
                run.completed_at = utcnow()
            await session.commit()

        logger.info("Completed eval run %s (%d evaluations)", run_id, len(results))
        return summary

    async def consume_once(self, batch_size: int = 5, block_ms: int = 500) -> int:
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

        processed = 0
        for _stream, messages in entries:
            for msg_id, fields in messages:
                raw_payload = fields.get("payload")
                if raw_payload:
                    try:
                        job = EvalJobEvent.model_validate_json(raw_payload)
                        await self.execute_run(job.run_id)
                        processed += 1
                    except Exception:
                        logger.exception("Eval job message %s failed", msg_id)
                await redis.xack(self.stream_name, self.group_name, msg_id)
        return processed

    async def run_forever(self, stop_event: asyncio.Event | None = None) -> None:
        logger.info("EvalRunner started (stream=%s, group=%s)", self.stream_name, self.group_name)
        while stop_event is None or not stop_event.is_set():
            try:
                await self.consume_once(batch_size=5, block_ms=500)
            except RedisError as exc:
                logger.warning("Redis error in eval runner (retrying in 1s): %s", exc)
                await asyncio.sleep(1.0)
            except Exception:
                logger.exception("Error in eval runner loop (retrying in 1s)")
                await asyncio.sleep(1.0)
