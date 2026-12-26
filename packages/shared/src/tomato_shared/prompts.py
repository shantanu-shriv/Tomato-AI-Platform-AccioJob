import logging
import re
from typing import Any

from pydantic import BaseModel, Field
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from tomato_shared.models import Prompt, PromptVersion
from tomato_shared.redis_client import KEY_PROMPT_LIVE_PREFIX

logger = logging.getLogger("tomato.prompts")

_VAR_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")
PROMPT_CACHE_TTL_SECONDS = 300


class ResolvedPrompt(BaseModel):
    prompt_id: str
    name: str
    version: int
    template: str
    variables: list[str] = Field(default_factory=list)
    recommended_model: str | None = None
    is_live: bool = True


def extract_template_variables(template: str) -> list[str]:
    """Return sorted unique {{variable}} names declared in a prompt template."""
    return sorted({m.group(1) for m in _VAR_RE.finditer(template or "")})


def render_prompt_template(
    template: str,
    variables: dict[str, Any] | None = None,
    strict: bool = False,
) -> str:
    """Safely render {{var}} placeholders without arbitrary code execution."""
    if not template:
        return ""
    values = variables or {}
    missing: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in values and values[key] is not None:
            return str(values[key])
        if strict:
            missing.append(key)
        return match.group(0)

    rendered = _VAR_RE.sub(_replace, template)
    if strict and missing:
        raise ValueError(f"Missing required prompt variables: {', '.join(sorted(set(missing)))}")
    return rendered


def _prompt_cache_key(name: str, version: int | None = None) -> str:
    if version is None:
        return f"{KEY_PROMPT_LIVE_PREFIX}{name}"
    return f"{KEY_PROMPT_LIVE_PREFIX}{name}:v{version}"


async def cache_live_prompt(redis: Redis, resolved: ResolvedPrompt) -> None:
    try:
        payload = resolved.model_dump_json()
        pipe = redis.pipeline(transaction=False)
        pipe.set(_prompt_cache_key(resolved.name, None), payload, ex=PROMPT_CACHE_TTL_SECONDS)
        pipe.set(
            _prompt_cache_key(resolved.name, resolved.version),
            payload,
            ex=PROMPT_CACHE_TTL_SECONDS,
        )
        await pipe.execute()
    except RedisError as exc:
        logger.debug("Redis prompt cache write skipped for %s: %s", resolved.name, exc)


async def get_cached_prompt(
    redis: Redis,
    name: str,
    version: int | None = None,
) -> ResolvedPrompt | None:
    """Fast Redis-only prompt lookup (zero Postgres session allocation on hit)."""
    try:
        cached = await redis.get(_prompt_cache_key(name, version))
        if cached:
            return ResolvedPrompt.model_validate_json(cached)
    except RedisError as exc:
        logger.debug("Redis prompt cache read skipped for %s: %s", name, exc)
    return None


async def invalidate_live_prompt_cache(redis: Redis, name: str) -> None:
    try:
        await redis.delete(_prompt_cache_key(name, None))
    except RedisError as exc:
        logger.debug("Redis prompt cache invalidate skipped for %s: %s", name, exc)


async def resolve_prompt(
    name: str,
    redis: Redis,
    session: AsyncSession,
    version: int | None = None,
) -> ResolvedPrompt | None:
    """
    Resolve a prompt by name.
    - Checks Redis cache first (<1 ms) for both live prompts and immutable pinned versions.
    - Falls back to Postgres on cache miss and warms Redis.
    """
    cached = await get_cached_prompt(redis=redis, name=name, version=version)
    if cached is not None:
        return cached

    prompt = (
        await session.execute(select(Prompt).where(Prompt.name == name))
    ).scalar_one_or_none()
    if prompt is None:
        return None

    target_version = version if version is not None else prompt.live_version
    if target_version is None:
        return None

    pv = (
        await session.execute(
            select(PromptVersion).where(
                PromptVersion.prompt_id == prompt.id,
                PromptVersion.version == target_version,
            )
        )
    ).scalar_one_or_none()
    if pv is None:
        return None

    resolved = ResolvedPrompt(
        prompt_id=prompt.id,
        name=prompt.name,
        version=pv.version,
        template=pv.template,
        variables=list(pv.variables or []),
        recommended_model=pv.recommended_model,
        is_live=(pv.version == prompt.live_version),
    )
    if version is None:
        await cache_live_prompt(redis, resolved)
    else:
        try:
            await redis.set(
                _prompt_cache_key(name, version),
                resolved.model_dump_json(),
                ex=PROMPT_CACHE_TTL_SECONDS,
            )
        except RedisError as exc:
            logger.debug("Redis pinned prompt cache write skipped for %s: %s", name, exc)
    return resolved
