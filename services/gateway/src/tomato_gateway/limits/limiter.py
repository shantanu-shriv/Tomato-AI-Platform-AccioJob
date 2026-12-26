import asyncio
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime

from redis.exceptions import RedisError
from sqlalchemy import update
from tomato_shared.database import get_session_factory
from tomato_shared.models import APIKey, Team, utcnow
from tomato_shared.redis_client import (
    KEY_BUDGET_INR_PREFIX,
    KEY_BUDGET_TOKENS_PREFIX,
    KEY_RPM_PREFIX,
    get_redis,
)
from tomato_shared.schemas import KeyAuthContext

from tomato_gateway.errors import GatewayError

logger = logging.getLogger("tomato.limits")

# Atomic single-roundtrip Lua script:
# 1. Check INR budget & token budget (does NOT consume RPM slot if budget exhausted)
# 2. Prune sliding 60s window for API key RPM & check limit
# 3. Record request in RPM window if allowed
#
# KEYS[1] = rpm zset key
# KEYS[2] = team spent_inr key
# KEYS[3] = team tokens_used key
# ARGV[1] = now_ms (int)
# ARGV[2] = window_ms (60000)
# ARGV[3] = rpm_limit (int)
# ARGV[4] = budget_inr (float)
# ARGV[5] = token_budget (int)
# ARGV[6] = unique_member (str)
_PREFLIGHT_LUA = """
local rpm_key = KEYS[1]
local inr_key = KEYS[2]
local tok_key = KEYS[3]

local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local rpm_limit = tonumber(ARGV[3])
local budget_inr = tonumber(ARGV[4])
local token_budget = tonumber(ARGV[5])
local member = ARGV[6]

local spent_inr = tonumber(redis.call('GET', inr_key) or '0')
local tokens_used = tonumber(redis.call('GET', tok_key) or '0')

if spent_inr >= budget_inr then
    return {0, 'budget_inr_exceeded', 0, 0, tostring(spent_inr), tostring(tokens_used)}
end

if tokens_used >= token_budget then
    return {0, 'token_budget_exceeded', 0, 0, tostring(spent_inr), tostring(tokens_used)}
end

local cutoff = now_ms - window_ms
redis.call('ZREMRANGEBYSCORE', rpm_key, '-inf', cutoff)
local current_count = redis.call('ZCARD', rpm_key)

if current_count >= rpm_limit then
    local oldest = redis.call('ZRANGE', rpm_key, 0, 0, 'WITHSCORES')
    local retry_ms = window_ms
    if oldest and oldest[2] then
        retry_ms = math.max(1000, tonumber(oldest[2]) + window_ms - now_ms)
    end
    return {0, 'rpm_limit_exceeded', 0, retry_ms, tostring(spent_inr), tostring(tokens_used)}
end

redis.call('ZADD', rpm_key, now_ms, member)
redis.call('PEXPIRE', rpm_key, window_ms + 5000)
local remaining = math.max(0, rpm_limit - current_count - 1)
return {1, 'ok', remaining, 0, tostring(spent_inr), tostring(tokens_used)}
"""


@dataclass
class PreflightResult:
    rpm_limit: int
    rpm_remaining: int
    spent_inr_before: float
    budget_inr: float
    tokens_used_before: int
    token_budget: int


# Coalesced background Postgres usage flush state (eliminates hot-row UPDATE contention)
USAGE_FLUSH_INTERVAL_SECONDS = 1.5
_pending_team_usage: dict[str, list[float | int]] = {}
_pending_key_last_used: dict[str, datetime] = {}
_flush_timer_task: asyncio.Task | None = None
_inflight_flush_tasks: set[asyncio.Task] = set()
_db_flush_count: int = 0


async def enforce_limits_preflight(
    auth_ctx: KeyAuthContext,
    request_id: str,
) -> PreflightResult:
    """
    Atomically check per-team INR/token budgets and per-key sliding-window RPM in 1 Redis call.
    Raises GatewayError(429) with clear OpenAI error payload and headers on violation.
    """
    rpm_key = f"{KEY_RPM_PREFIX}{auth_ctx.api_key_id}"
    inr_key = f"{KEY_BUDGET_INR_PREFIX}{auth_ctx.team_id}"
    tok_key = f"{KEY_BUDGET_TOKENS_PREFIX}{auth_ctx.team_id}"
    now_ms = int(time.time() * 1000)

    try:
        redis = get_redis()
        res = await redis.eval(
            _PREFLIGHT_LUA,
            3,
            rpm_key,
            inr_key,
            tok_key,
            now_ms,
            60_000,
            auth_ctx.rpm_limit,
            auth_ctx.budget_inr,
            auth_ctx.token_budget,
            f"{now_ms}:{request_id}",
        )
    except RedisError as exc:
        logger.warning("Redis preflight check unavailable (failing open): %s", exc)
        return PreflightResult(
            rpm_limit=auth_ctx.rpm_limit,
            rpm_remaining=max(0, auth_ctx.rpm_limit - 1),
            spent_inr_before=0.0,
            budget_inr=auth_ctx.budget_inr,
            tokens_used_before=0,
            token_budget=auth_ctx.token_budget,
        )

    allowed = int(res[0]) == 1
    reason = str(res[1])
    remaining = int(res[2])
    retry_ms = int(res[3])
    spent_inr = float(res[4])
    tokens_used = int(float(res[5]))

    if not allowed:
        if reason == "budget_inr_exceeded":
            raise GatewayError(
                status_code=429,
                message=(
                    f"Team INR budget exceeded "
                    f"(spent ₹{spent_inr:.4f} / limit ₹{auth_ctx.budget_inr:.4f})."
                ),
                error_type="rate_limit_error",
                code="budget_exceeded",
                headers={
                    "X-Budget-Limit-INR": f"{auth_ctx.budget_inr:.6f}",
                    "X-Budget-Spent-INR": f"{spent_inr:.6f}",
                    "X-Budget-Remaining-INR": "0.000000",
                },
            )
        if reason == "token_budget_exceeded":
            raise GatewayError(
                status_code=429,
                message=(
                    f"Team token budget exceeded "
                    f"(used {tokens_used} / limit {auth_ctx.token_budget} tokens)."
                ),
                error_type="rate_limit_error",
                code="token_budget_exceeded",
                headers={
                    "X-Token-Budget-Limit": str(auth_ctx.token_budget),
                    "X-Token-Budget-Used": str(tokens_used),
                    "X-Token-Budget-Remaining": "0",
                },
            )
        retry_after_sec = max(1, math.ceil(retry_ms / 1000.0))
        raise GatewayError(
            status_code=429,
            message=(
                f"Rate limit exceeded: {auth_ctx.rpm_limit} requests per minute for this API key. "
                f"Retry after {retry_after_sec}s."
            ),
            error_type="rate_limit_error",
            code="rate_limit_exceeded",
            headers={
                "Retry-After": str(retry_after_sec),
                "X-RateLimit-Limit": str(auth_ctx.rpm_limit),
                "X-RateLimit-Remaining": "0",
            },
        )

    return PreflightResult(
        rpm_limit=auth_ctx.rpm_limit,
        rpm_remaining=remaining,
        spent_inr_before=spent_inr,
        budget_inr=auth_ctx.budget_inr,
        tokens_used_before=tokens_used,
        token_budget=auth_ctx.token_budget,
    )


async def _persist_usage_batch(
    team_deltas: dict[str, list[float | int]],
    key_timestamps: dict[str, datetime],
) -> None:
    global _db_flush_count
    if not team_deltas and not key_timestamps:
        return
    try:
        async with get_session_factory()() as session:
            # Update in deterministic sorted order to avoid lock-order inversion deadlocks
            for team_id in sorted(team_deltas):
                cost_delta, tok_delta = team_deltas[team_id]
                await session.execute(
                    update(Team)
                    .where(Team.id == team_id)
                    .values(
                        spent_inr=Team.spent_inr + float(cost_delta),
                        tokens_used=Team.tokens_used + int(tok_delta),
                    )
                )
            for key_id in sorted(key_timestamps):
                await session.execute(
                    update(APIKey)
                    .where(APIKey.id == key_id)
                    .values(last_used_at=key_timestamps[key_id])
                )
            await session.commit()
            _db_flush_count += 1
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Background Postgres batched usage sync failed (%d teams): %s",
            len(team_deltas),
            exc,
        )
        # Re-queue deltas so transient DB hiccups do not lose spend accounting
        for team_id, (cost_delta, tok_delta) in team_deltas.items():
            entry = _pending_team_usage.setdefault(team_id, [0.0, 0])
            entry[0] = float(entry[0]) + float(cost_delta)
            entry[1] = int(entry[1]) + int(tok_delta)
        for key_id, ts in key_timestamps.items():
            existing = _pending_key_last_used.get(key_id)
            if existing is None or ts > existing:
                _pending_key_last_used[key_id] = ts


async def _flush_pending_usage_once() -> None:
    if not _pending_team_usage and not _pending_key_last_used:
        return
    team_deltas = dict(_pending_team_usage)
    key_timestamps = dict(_pending_key_last_used)
    _pending_team_usage.clear()
    _pending_key_last_used.clear()
    await _persist_usage_batch(team_deltas, key_timestamps)


async def _delayed_coalesced_flush() -> None:
    global _flush_timer_task
    try:
        await asyncio.sleep(USAGE_FLUSH_INTERVAL_SECONDS)
    except asyncio.CancelledError:
        return
    finally:
        if _flush_timer_task is asyncio.current_task():
            _flush_timer_task = None

    task = asyncio.create_task(_flush_pending_usage_once())
    _inflight_flush_tasks.add(task)
    task.add_done_callback(_inflight_flush_tasks.discard)


def _schedule_coalesced_flush() -> None:
    global _flush_timer_task
    if _flush_timer_task is not None and not _flush_timer_task.done():
        return
    try:
        _flush_timer_task = asyncio.create_task(_delayed_coalesced_flush())
    except RuntimeError:
        _flush_timer_task = None


async def record_usage(
    auth_ctx: KeyAuthContext,
    cost_inr: float,
    total_tokens: int,
    sync_db_immediately: bool = False,
) -> tuple[float, int]:
    """
    Atomically deduct exact provider tokens and INR cost in Redis (immediate enforcement)
    and coalesce Postgres writes across requests to eliminate hot-row lock contention.
    Returns (new_spent_inr, new_tokens_used).
    """
    cost_inr = max(0.0, float(cost_inr))
    total_tokens = max(0, int(total_tokens))

    new_spent_inr = cost_inr
    new_tokens_used = total_tokens
    try:
        redis = get_redis()
        pipe = redis.pipeline(transaction=False)
        pipe.incrbyfloat(f"{KEY_BUDGET_INR_PREFIX}{auth_ctx.team_id}", cost_inr)
        pipe.incrby(f"{KEY_BUDGET_TOKENS_PREFIX}{auth_ctx.team_id}", total_tokens)
        r_inr, r_tok = await pipe.execute()
        new_spent_inr = float(r_inr)
        new_tokens_used = int(r_tok)
    except RedisError as exc:
        logger.warning("Redis usage accounting update failed for team %s: %s", auth_ctx.team_id, exc)

    if sync_db_immediately:
        await _persist_usage_batch(
            {auth_ctx.team_id: [cost_inr, total_tokens]},
            {auth_ctx.api_key_id: utcnow()},
        )
    else:
        entry = _pending_team_usage.setdefault(auth_ctx.team_id, [0.0, 0])
        entry[0] = float(entry[0]) + cost_inr
        entry[1] = int(entry[1]) + total_tokens
        _pending_key_last_used[auth_ctx.api_key_id] = utcnow()
        _schedule_coalesced_flush()

    return round(new_spent_inr, 6), new_tokens_used


async def flush_usage_background_tasks() -> None:
    """Immediately flush any coalesced usage deltas to Postgres (used on shutdown/tests)."""
    global _flush_timer_task
    if _flush_timer_task is not None and not _flush_timer_task.done():
        _flush_timer_task.cancel()
        try:
            await _flush_timer_task
        except asyncio.CancelledError:
            pass
    _flush_timer_task = None

    if _inflight_flush_tasks:
        await asyncio.gather(*list(_inflight_flush_tasks), return_exceptions=True)

    await _flush_pending_usage_once()
