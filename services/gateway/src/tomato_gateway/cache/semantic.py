import asyncio
import hashlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from redis.exceptions import RedisError
from sqlalchemy import delete, text, update
from tomato_shared.config import get_settings
from tomato_shared.database import get_session_factory
from tomato_shared.embeddings import embed_text, is_embedding_model_loaded
from tomato_shared.models import SemanticCacheEntry, utcnow
from tomato_shared.redis_client import KEY_CACHE_STATS_PREFIX, get_redis
from tomato_shared.schemas import KeyAuthContext

logger = logging.getLogger("tomato.cache.semantic")

_cache_bg_tasks: set[asyncio.Task] = set()
# Short-TTL L1 exact-key mirror (team_id, model_bucket, prompt_hash) -> (mono_exp, entry_id, response_json)
_L1_EXACT_CACHE: dict[tuple[str, str, str], tuple[float, str, dict[str, Any]]] = {}
_L1_EXACT_MAX = 1024
_L1_EXACT_TTL_CAP = 5.0


def _prompt_hash(prompt_text: str) -> str:
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:24]


@dataclass
class SemanticCacheHit:
    entry_id: str
    response_json: dict[str, Any]
    similarity: float


def is_cache_eligible(
    payload: dict[str, Any],
    auth_ctx: KeyAuthContext,
    chaos_active: bool = False,
    bypass_header: bool = False,
) -> bool:
    """Determine if a request is safe and configured to use the semantic cache."""
    settings = get_settings()
    if not settings.semantic_cache_enabled or not auth_ctx.cache_enabled:
        return False
    if bypass_header or chaos_active:
        return False
    # Skip tool-calling flows (dynamic external state)
    if payload.get("tools"):
        return False
    for msg in payload.get("messages") or []:
        if msg.get("role") == "tool" or msg.get("tool_calls"):
            return False
    # High temperature requests explicitly ask for stochastic creativity
    temp = payload.get("temperature")
    return not (temp is not None and float(temp) > 0.8)


def build_model_bucket(
    effective_policy: str,
    requested_model: str,
    pinned_provider: str | None,
    response_format: dict[str, Any] | None,
) -> str:
    rf_hash = (
        hashlib.sha256(json.dumps(response_format, sort_keys=True).encode()).hexdigest()[:8]
        if response_format
        else "plain"
    )
    model_part = (
        f"policy:{effective_policy}"
        if requested_model.lower() == "auto"
        else f"model:{requested_model}"
    )
    prov_part = f":prov:{pinned_provider}" if pinned_provider else ""
    return f"{model_part}{prov_part}:rf:{rf_hash}"[:128]


def canonicalize_messages_for_embedding(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            parts.append(f"{role}: {content.strip()}")
        elif isinstance(content, list):
            texts = [
                str(p.get("text", "")).strip()
                for p in content
                if isinstance(p, dict) and p.get("text")
            ]
            if texts:
                parts.append(f"{role}: {' '.join(texts)}")
    return "\n".join(parts)


async def _record_cache_stat(team_id: str, hit: bool, timed_out: bool = False) -> None:
    field = "hits" if hit else "misses"
    try:
        redis = get_redis()
        pipe = redis.pipeline(transaction=False)
        pipe.hincrby(f"{KEY_CACHE_STATS_PREFIX}{team_id}", field, 1)
        pipe.hincrby(f"{KEY_CACHE_STATS_PREFIX}global", field, 1)
        if timed_out:
            pipe.hincrby(f"{KEY_CACHE_STATS_PREFIX}{team_id}", "timeouts", 1)
            pipe.hincrby(f"{KEY_CACHE_STATS_PREFIX}global", "timeouts", 1)
        await pipe.execute()
    except RedisError as exc:
        logger.debug("Redis cache stat update skipped: %s", exc)


def _schedule_cache_stat(team_id: str, hit: bool, timed_out: bool = False) -> None:
    try:
        task = asyncio.create_task(_record_cache_stat(team_id, hit=hit, timed_out=timed_out))
    except RuntimeError:
        return
    _cache_bg_tasks.add(task)
    task.add_done_callback(_cache_bg_tasks.discard)


async def _increment_hit_count_db(entry_id: str) -> None:
    try:
        async with get_session_factory()() as session:
            await session.execute(
                update(SemanticCacheEntry)
                .where(SemanticCacheEntry.id == entry_id)
                .values(hit_count=SemanticCacheEntry.hit_count + 1)
            )
            await session.commit()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Background cache hit_count update failed: %s", exc)


def _format_vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


async def _lookup_l2_pgvector(
    team_id: str,
    model_bucket: str,
    prompt_text: str,
    threshold: float,
    l1_key: tuple[str, str, str],
) -> tuple[SemanticCacheHit | None, list[float]]:
    query_vec = await embed_text(prompt_text)
    vec_literal = _format_vector_literal(query_vec)

    try:
        async with get_session_factory()() as session:
            row = (
                await session.execute(
                    text(
                        """
                        SELECT id, response_json, 1 - (embedding <=> CAST(:qvec AS vector)) AS similarity
                        FROM semantic_cache
                        WHERE team_id = :team_id
                          AND model_bucket = :model_bucket
                          AND expires_at > NOW()
                        ORDER BY embedding <=> CAST(:qvec AS vector)
                        LIMIT 1
                        """
                    ),
                    {
                        "qvec": vec_literal,
                        "team_id": team_id,
                        "model_bucket": model_bucket,
                    },
                )
            ).first()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Semantic cache lookup failed (falling back to miss): %s", exc)
        return None, query_vec

    if row is not None and float(row.similarity) >= threshold:
        _schedule_cache_stat(team_id, hit=True)
        task = asyncio.create_task(_increment_hit_count_db(row.id))
        _cache_bg_tasks.add(task)
        task.add_done_callback(_cache_bg_tasks.discard)
        if float(row.similarity) >= 0.999:
            if len(_L1_EXACT_CACHE) >= _L1_EXACT_MAX:
                _L1_EXACT_CACHE.pop(next(iter(_L1_EXACT_CACHE)))
            _L1_EXACT_CACHE[l1_key] = (
                time.monotonic() + _L1_EXACT_TTL_CAP,
                row.id,
                dict(row.response_json),
            )
        return (
            SemanticCacheHit(
                entry_id=row.id,
                response_json=dict(row.response_json),
                similarity=round(float(row.similarity), 4),
            ),
            query_vec,
        )

    _schedule_cache_stat(team_id, hit=False)
    return None, query_vec


async def lookup_semantic_cache(
    team_id: str,
    model_bucket: str,
    prompt_text: str,
    threshold: float,
    timeout_ms: float | None = None,
) -> tuple[SemanticCacheHit | None, list[float]]:
    """
    Embed prompt_text and search pgvector for the closest unexpired cache entry
    strictly isolated to `team_id` and `model_bucket`, with a fail-open latency ceiling.
    Returns (hit_or_none, query_embedding) so misses can reuse the embedding on write.
    """
    p_hash = _prompt_hash(prompt_text)
    l1_key = (team_id, model_bucket, p_hash)
    l1_entry = _L1_EXACT_CACHE.get(l1_key)
    if l1_entry is not None:
        exp_mono, entry_id, resp_json = l1_entry
        if time.monotonic() < exp_mono:
            _schedule_cache_stat(team_id, hit=True)
            return (
                SemanticCacheHit(
                    entry_id=entry_id,
                    response_json=dict(resp_json),
                    similarity=1.0,
                ),
                [],
            )
        _L1_EXACT_CACHE.pop(l1_key, None)

    coro = _lookup_l2_pgvector(
        team_id=team_id,
        model_bucket=model_bucket,
        prompt_text=prompt_text,
        threshold=threshold,
        l1_key=l1_key,
    )

    # Enforce strict fail-open latency cap once ONNX is loaded (or whenever explicitly overridden)
    effective_timeout_ms = (
        timeout_ms
        if timeout_ms is not None
        else (
            get_settings().semantic_cache_lookup_timeout_ms
            if is_embedding_model_loaded()
            else 0.0
        )
    )
    if effective_timeout_ms and effective_timeout_ms > 0:
        try:
            return await asyncio.wait_for(coro, timeout=effective_timeout_ms / 1000.0)
        except TimeoutError:
            logger.warning(
                "Semantic cache lookup exceeded %.1fms ceiling (failing open to miss)",
                effective_timeout_ms,
            )
            _schedule_cache_stat(team_id, hit=False, timed_out=True)
            return None, []

    return await coro


async def _write_cache_entry_db(
    team_id: str,
    model_bucket: str,
    prompt_text: str,
    embedding: list[float],
    response_json: dict[str, Any],
    ttl_seconds: int,
) -> None:
    try:
        async with get_session_factory()() as session:
            entry = SemanticCacheEntry(
                team_id=team_id,
                model_bucket=model_bucket,
                prompt_text=prompt_text[:4000],
                embedding=embedding,
                response_json=response_json,
                expires_at=utcnow() + timedelta(seconds=max(1, ttl_seconds)),
            )
            session.add(entry)
            await session.commit()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Background semantic cache write failed: %s", exc)


def invalidate_l1_cache(team_id: str | None = None) -> None:
    if team_id is None:
        _L1_EXACT_CACHE.clear()
        return
    for k in [key for key in _L1_EXACT_CACHE if key[0] == team_id]:
        _L1_EXACT_CACHE.pop(k, None)


def schedule_cache_store(
    team_id: str,
    model_bucket: str,
    prompt_text: str,
    embedding: list[float],
    response_json: dict[str, Any],
    ttl_seconds: int,
) -> None:
    """Persist a semantic cache entry asynchronously so cache misses pay zero DB write latency."""
    l1_key = (team_id, model_bucket, _prompt_hash(prompt_text))
    if len(_L1_EXACT_CACHE) >= _L1_EXACT_MAX:
        _L1_EXACT_CACHE.pop(next(iter(_L1_EXACT_CACHE)))
    _L1_EXACT_CACHE[l1_key] = (
        time.monotonic() + min(_L1_EXACT_TTL_CAP, max(1.0, float(ttl_seconds))),
        "l1",
        dict(response_json),
    )
    if not embedding:
        return
    task = asyncio.create_task(
        _write_cache_entry_db(
            team_id=team_id,
            model_bucket=model_bucket,
            prompt_text=prompt_text,
            embedding=embedding,
            response_json=response_json,
            ttl_seconds=ttl_seconds,
        )
    )
    _cache_bg_tasks.add(task)
    task.add_done_callback(_cache_bg_tasks.discard)


async def flush_cache_background_tasks() -> None:
    if _cache_bg_tasks:
        await asyncio.gather(*list(_cache_bg_tasks), return_exceptions=True)


async def replay_cached_as_sse(response_json: dict[str, Any]) -> AsyncIterator[str]:
    """Replay a cached OpenAI completion JSON as a valid OpenAI SSE stream."""
    cid = response_json.get("id") or f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(response_json.get("created") or time.time())
    model = response_json.get("model") or "cached"
    choices = response_json.get("choices") or []
    content = ""
    if choices and isinstance(choices[0].get("message"), dict):
        content = str(choices[0]["message"].get("content") or "")

    yield (
        "data: "
        + json.dumps(
            {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            },
            separators=(",", ":"),
        )
        + "\n\n"
    )
    if content:
        yield (
            "data: "
            + json.dumps(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {"index": 0, "delta": {"content": content}, "finish_reason": None}
                    ],
                },
                separators=(",", ":"),
            )
            + "\n\n"
        )
    yield (
        "data: "
        + json.dumps(
            {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": response_json.get("usage")
                or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
            separators=(",", ":"),
        )
        + "\n\n"
    )
    yield "data: [DONE]\n\n"


async def get_cache_stats(team_id: str | None = None) -> dict[str, Any]:
    key = f"{KEY_CACHE_STATS_PREFIX}{team_id}" if team_id else f"{KEY_CACHE_STATS_PREFIX}global"
    hits = 0
    misses = 0
    try:
        raw = await get_redis().hgetall(key)
        hits = int(raw.get("hits", 0))
        misses = int(raw.get("misses", 0))
    except RedisError:
        pass
    total = hits + misses
    hit_rate = round(hits / total, 4) if total > 0 else 0.0
    return {
        "scope": team_id or "global",
        "hits": hits,
        "misses": misses,
        "total": total,
        "hit_rate": hit_rate,
    }


async def clear_team_cache(team_id: str) -> int:
    for k in [key for key in _L1_EXACT_CACHE if key[0] == team_id]:
        _L1_EXACT_CACHE.pop(k, None)
    async with get_session_factory()() as session:
        res = await session.execute(
            delete(SemanticCacheEntry).where(SemanticCacheEntry.team_id == team_id)
        )
        await session.commit()
        return int(res.rowcount or 0)
