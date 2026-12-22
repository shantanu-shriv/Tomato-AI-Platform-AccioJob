import hashlib
import logging
import secrets

from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from tomato_shared.models import APIKey, Team
from tomato_shared.redis_client import KEY_APIKEY_PREFIX
from tomato_shared.schemas import KeyAuthContext

logger = logging.getLogger("tomato.auth")
AUTH_CACHE_TTL_SECONDS = 300


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    """Generate a new API key and return (raw_key, key_prefix, key_hash)."""
    raw_key = f"tmt_{secrets.token_hex(24)}"
    key_prefix = raw_key[:12]
    key_hash = hash_api_key(raw_key)
    return raw_key, key_prefix, key_hash


def build_auth_context(team: Team, api_key: APIKey) -> KeyAuthContext:
    return KeyAuthContext(
        api_key_id=api_key.id,
        team_id=team.id,
        team_name=team.name,
        is_active=api_key.is_active,
        rpm_limit=api_key.rpm_limit,
        budget_inr=team.budget_inr,
        token_budget=team.token_budget,
        routing_policy=team.routing_policy,
        blocked_topics=list(team.blocked_topics or []),
        cache_enabled=team.cache_enabled,
        cache_similarity_threshold=team.cache_similarity_threshold,
        cache_ttl_seconds=team.cache_ttl_seconds,
        shadow_enabled=team.shadow_enabled,
        shadow_sample_rate=team.shadow_sample_rate,
        shadow_provider=team.shadow_provider,
        shadow_model=team.shadow_model,
    )


async def cache_key_context(
    redis: Redis,
    key_hash: str,
    ctx: KeyAuthContext,
    ttl: int = AUTH_CACHE_TTL_SECONDS,
) -> None:
    await redis.set(f"{KEY_APIKEY_PREFIX}{key_hash}", ctx.model_dump_json(), ex=ttl)


async def invalidate_key_cache(redis: Redis, key_hashes: list[str]) -> None:
    if not key_hashes:
        return
    keys = [f"{KEY_APIKEY_PREFIX}{h}" for h in key_hashes]
    await redis.delete(*keys)


async def sync_team_keys_cache(
    session: AsyncSession,
    redis: Redis,
    team_id: str,
) -> None:
    """Refresh Redis cache for all active keys of a team and evict inactive ones."""
    result = await session.execute(
        select(Team).options(selectinload(Team.api_keys)).where(Team.id == team_id)
    )
    team = result.scalar_one_or_none()
    if team is None:
        return

    pipe = redis.pipeline(transaction=False)
    for key in team.api_keys:
        redis_key = f"{KEY_APIKEY_PREFIX}{key.key_hash}"
        if key.is_active:
            ctx = build_auth_context(team, key)
            pipe.set(redis_key, ctx.model_dump_json(), ex=AUTH_CACHE_TTL_SECONDS)
        else:
            pipe.delete(redis_key)
    await pipe.execute()


async def resolve_api_key(
    raw_key: str,
    redis: Redis,
    session: AsyncSession,
) -> KeyAuthContext | None:
    """Fast-path API key lookup via Redis with transparent Postgres fallback."""
    if not raw_key:
        return None

    key_hash = hash_api_key(raw_key)
    redis_key = f"{KEY_APIKEY_PREFIX}{key_hash}"

    # L1: Redis hot cache
    try:
        cached = await redis.get(redis_key)
        if cached:
            ctx = KeyAuthContext.model_validate_json(cached)
            return ctx if ctx.is_active else None
    except RedisError as exc:
        logger.debug("Redis auth cache read skipped: %s", exc)

    # L2: Postgres authoritative lookup
    result = await session.execute(
        select(APIKey)
        .options(selectinload(APIKey.team))
        .where(APIKey.key_hash == key_hash)
    )
    api_key = result.scalar_one_or_none()
    if api_key is None or not api_key.is_active or api_key.team is None:
        return None

    ctx = build_auth_context(api_key.team, api_key)
    try:
        await cache_key_context(redis, key_hash, ctx)
    except RedisError as exc:
        logger.debug("Redis auth cache write skipped: %s", exc)
    return ctx
