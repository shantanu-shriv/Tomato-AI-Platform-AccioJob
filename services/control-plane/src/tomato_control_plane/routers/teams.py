import logging
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from redis.exceptions import RedisError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from tomato_shared.auth import (
    build_auth_context,
    cache_key_context,
    generate_api_key,
    invalidate_key_cache,
    sync_team_keys_cache,
)
from tomato_shared.database import get_db_session
from tomato_shared.models import APIKey, Team
from tomato_shared.redis_client import (
    KEY_BUDGET_INR_PREFIX,
    KEY_BUDGET_TOKENS_PREFIX,
    get_redis,
)

router = APIRouter(prefix="/api", tags=["teams-and-keys"])
logger = logging.getLogger("tomato.control_plane.teams")

RoutingPolicyType = Literal["cheapest", "fastest", "best_quality"]


class TeamCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    routing_policy: RoutingPolicyType = "cheapest"
    budget_inr: float = Field(default=500.0, ge=0.0)
    token_budget: int = Field(default=10_000_000, ge=0)
    blocked_topics: list[str] = Field(default_factory=list)
    cache_enabled: bool = True
    cache_similarity_threshold: float = Field(default=0.92, ge=0.5, le=1.0)
    cache_ttl_seconds: int = Field(default=3600, ge=10)
    shadow_enabled: bool = False
    shadow_sample_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    shadow_provider: str | None = None
    shadow_model: str | None = None
    create_default_key: bool = True
    default_key_rpm: int = Field(default=60, ge=1)


class TeamUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=128)
    routing_policy: RoutingPolicyType | None = None
    budget_inr: float | None = Field(default=None, ge=0.0)
    token_budget: int | None = Field(default=None, ge=0)
    blocked_topics: list[str] | None = None
    cache_enabled: bool | None = None
    cache_similarity_threshold: float | None = Field(default=None, ge=0.5, le=1.0)
    cache_ttl_seconds: int | None = Field(default=None, ge=10)
    shadow_enabled: bool | None = None
    shadow_sample_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    shadow_provider: str | None = None
    shadow_model: str | None = None


class APIKeyCreateRequest(BaseModel):
    name: str = Field(default="default", min_length=1, max_length=128)
    rpm_limit: int = Field(default=60, ge=1)


class APIKeyUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=128)
    rpm_limit: int | None = Field(default=None, ge=1)
    is_active: bool | None = None


class APIKeyView(BaseModel):
    id: str
    team_id: str
    name: str
    key_prefix: str
    rpm_limit: int
    is_active: bool
    created_at: datetime
    last_used_at: datetime | None = None


class APIKeyCreatedView(APIKeyView):
    api_key: str


class TeamView(BaseModel):
    id: str
    name: str
    routing_policy: str
    budget_inr: float
    spent_inr: float
    token_budget: int
    tokens_used: int
    blocked_topics: list[str]
    cache_enabled: bool
    cache_similarity_threshold: float
    cache_ttl_seconds: int
    shadow_enabled: bool
    shadow_sample_rate: float
    shadow_provider: str | None
    shadow_model: str | None
    created_at: datetime
    api_keys: list[APIKeyView] = Field(default_factory=list)


class TeamCreatedView(TeamView):
    initial_api_key: str | None = None


async def _live_team_usage(team: Team) -> tuple[float, int]:
    """Read highest of Postgres and Redis real-time spend counters."""
    spent_inr = team.spent_inr
    tokens_used = team.tokens_used
    try:
        redis = get_redis()
        r_inr, r_tok = await redis.mget(
            f"{KEY_BUDGET_INR_PREFIX}{team.id}",
            f"{KEY_BUDGET_TOKENS_PREFIX}{team.id}",
        )
        if r_inr is not None:
            spent_inr = max(spent_inr, float(r_inr))
        if r_tok is not None:
            tokens_used = max(tokens_used, int(r_tok))
    except RedisError as exc:
        logger.debug("Redis live usage read skipped: %s", exc)
    return round(spent_inr, 6), tokens_used


def _key_view(k: APIKey) -> APIKeyView:
    return APIKeyView(
        id=k.id,
        team_id=k.team_id,
        name=k.name,
        key_prefix=k.key_prefix,
        rpm_limit=k.rpm_limit,
        is_active=k.is_active,
        created_at=k.created_at,
        last_used_at=k.last_used_at,
    )


async def _team_view(team: Team) -> TeamView:
    spent_inr, tokens_used = await _live_team_usage(team)
    return TeamView(
        id=team.id,
        name=team.name,
        routing_policy=team.routing_policy,
        budget_inr=team.budget_inr,
        spent_inr=spent_inr,
        token_budget=team.token_budget,
        tokens_used=tokens_used,
        blocked_topics=list(team.blocked_topics or []),
        cache_enabled=team.cache_enabled,
        cache_similarity_threshold=team.cache_similarity_threshold,
        cache_ttl_seconds=team.cache_ttl_seconds,
        shadow_enabled=team.shadow_enabled,
        shadow_sample_rate=team.shadow_sample_rate,
        shadow_provider=team.shadow_provider,
        shadow_model=team.shadow_model,
        created_at=team.created_at,
        api_keys=[_key_view(k) for k in team.api_keys],
    )


@router.post("/teams", response_model=TeamCreatedView, status_code=status.HTTP_201_CREATED)
async def create_team(
    payload: TeamCreateRequest,
    session: AsyncSession = Depends(get_db_session),
):
    existing = await session.execute(select(Team).where(Team.name == payload.name))
    if existing.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Team '{payload.name}' already exists",
        )

    team = Team(
        name=payload.name,
        routing_policy=payload.routing_policy,
        budget_inr=payload.budget_inr,
        token_budget=payload.token_budget,
        blocked_topics=payload.blocked_topics,
        cache_enabled=payload.cache_enabled,
        cache_similarity_threshold=payload.cache_similarity_threshold,
        cache_ttl_seconds=payload.cache_ttl_seconds,
        shadow_enabled=payload.shadow_enabled,
        shadow_sample_rate=payload.shadow_sample_rate,
        shadow_provider=payload.shadow_provider,
        shadow_model=payload.shadow_model,
    )
    session.add(team)
    await session.flush()

    raw_key: str | None = None
    created_keys: list[APIKey] = []
    if payload.create_default_key:
        raw_key, key_prefix, key_hash = generate_api_key()
        api_key = APIKey(
            team_id=team.id,
            name="default",
            key_prefix=key_prefix,
            key_hash=key_hash,
            rpm_limit=payload.default_key_rpm,
            is_active=True,
        )
        session.add(api_key)
        created_keys.append(api_key)

    await session.commit()
    await session.refresh(team)

    if created_keys:
        redis = get_redis()
        for k in created_keys:
            await session.refresh(k)
            await cache_key_context(redis, k.key_hash, build_auth_context(team, k))

    team_loaded = (
        await session.execute(
            select(Team).options(selectinload(Team.api_keys)).where(Team.id == team.id)
        )
    ).scalar_one()
    view = await _team_view(team_loaded)
    return TeamCreatedView(**view.model_dump(), initial_api_key=raw_key)


@router.get("/teams", response_model=list[TeamView])
async def list_teams(session: AsyncSession = Depends(get_db_session)):
    result = await session.execute(
        select(Team).options(selectinload(Team.api_keys)).order_by(Team.created_at.desc())
    )
    teams = result.scalars().all()
    return [await _team_view(t) for t in teams]


@router.get("/teams/{team_id}", response_model=TeamView)
async def get_team(team_id: str, session: AsyncSession = Depends(get_db_session)):
    result = await session.execute(
        select(Team).options(selectinload(Team.api_keys)).where(Team.id == team_id)
    )
    team = result.scalar_one_or_none()
    if team is None:
        raise HTTPException(status_code=404, detail="Team not found")
    return await _team_view(team)


@router.get("/teams/{team_id}/usage")
async def get_team_usage(team_id: str, session: AsyncSession = Depends(get_db_session)):
    result = await session.execute(select(Team).where(Team.id == team_id))
    team = result.scalar_one_or_none()
    if team is None:
        raise HTTPException(status_code=404, detail="Team not found")
    spent_inr, tokens_used = await _live_team_usage(team)
    return {
        "team_id": team.id,
        "team_name": team.name,
        "budget_inr": team.budget_inr,
        "spent_inr": spent_inr,
        "remaining_inr": round(max(0.0, team.budget_inr - spent_inr), 6),
        "token_budget": team.token_budget,
        "tokens_used": tokens_used,
        "remaining_tokens": max(0, team.token_budget - tokens_used),
    }


@router.patch("/teams/{team_id}", response_model=TeamView)
async def update_team(
    team_id: str,
    payload: TeamUpdateRequest,
    session: AsyncSession = Depends(get_db_session),
):
    result = await session.execute(
        select(Team).options(selectinload(Team.api_keys)).where(Team.id == team_id)
    )
    team = result.scalar_one_or_none()
    if team is None:
        raise HTTPException(status_code=404, detail="Team not found")

    updates = payload.model_dump(exclude_unset=True)
    if "name" in updates and updates["name"] != team.name:
        dup = (
            await session.execute(select(Team).where(Team.name == updates["name"]))
        ).scalar_one_or_none()
        if dup is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Team '{updates['name']}' already exists",
            )
    for field, value in updates.items():
        setattr(team, field, value)

    await session.commit()
    await session.refresh(team)
    await sync_team_keys_cache(session, get_redis(), team.id)
    return await _team_view(team)


@router.post("/teams/{team_id}/reset-budget", response_model=TeamView)
async def reset_team_budget(team_id: str, session: AsyncSession = Depends(get_db_session)):
    result = await session.execute(
        select(Team).options(selectinload(Team.api_keys)).where(Team.id == team_id)
    )
    team = result.scalar_one_or_none()
    if team is None:
        raise HTTPException(status_code=404, detail="Team not found")

    team.spent_inr = 0.0
    team.tokens_used = 0
    await session.commit()

    redis = get_redis()
    await redis.delete(
        f"{KEY_BUDGET_INR_PREFIX}{team.id}",
        f"{KEY_BUDGET_TOKENS_PREFIX}{team.id}",
    )
    return await _team_view(team)


@router.delete("/teams/{team_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_team(team_id: str, session: AsyncSession = Depends(get_db_session)):
    result = await session.execute(
        select(Team).options(selectinload(Team.api_keys)).where(Team.id == team_id)
    )
    team = result.scalar_one_or_none()
    if team is None:
        raise HTTPException(status_code=404, detail="Team not found")

    key_hashes = [k.key_hash for k in team.api_keys]
    await session.delete(team)
    await session.commit()

    redis = get_redis()
    await invalidate_key_cache(redis, key_hashes)
    await redis.delete(
        f"{KEY_BUDGET_INR_PREFIX}{team_id}",
        f"{KEY_BUDGET_TOKENS_PREFIX}{team_id}",
    )


@router.post(
    "/teams/{team_id}/keys",
    response_model=APIKeyCreatedView,
    status_code=status.HTTP_201_CREATED,
)
async def create_api_key(
    team_id: str,
    payload: APIKeyCreateRequest,
    session: AsyncSession = Depends(get_db_session),
):
    result = await session.execute(select(Team).where(Team.id == team_id))
    team = result.scalar_one_or_none()
    if team is None:
        raise HTTPException(status_code=404, detail="Team not found")

    raw_key, key_prefix, key_hash = generate_api_key()
    api_key = APIKey(
        team_id=team.id,
        name=payload.name,
        key_prefix=key_prefix,
        key_hash=key_hash,
        rpm_limit=payload.rpm_limit,
        is_active=True,
    )
    session.add(api_key)
    await session.commit()
    await session.refresh(api_key)

    await cache_key_context(get_redis(), key_hash, build_auth_context(team, api_key))
    return APIKeyCreatedView(**_key_view(api_key).model_dump(), api_key=raw_key)


@router.patch("/keys/{key_id}", response_model=APIKeyView)
async def update_api_key(
    key_id: str,
    payload: APIKeyUpdateRequest,
    session: AsyncSession = Depends(get_db_session),
):
    result = await session.execute(
        select(APIKey).options(selectinload(APIKey.team)).where(APIKey.id == key_id)
    )
    api_key = result.scalar_one_or_none()
    if api_key is None:
        raise HTTPException(status_code=404, detail="API key not found")

    updates = payload.model_dump(exclude_unset=True)
    for field, value in updates.items():
        setattr(api_key, field, value)

    await session.commit()
    await session.refresh(api_key)

    redis = get_redis()
    if api_key.is_active:
        await cache_key_context(redis, api_key.key_hash, build_auth_context(api_key.team, api_key))
    else:
        await invalidate_key_cache(redis, [api_key.key_hash])
    return _key_view(api_key)


@router.delete("/keys/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_api_key(key_id: str, session: AsyncSession = Depends(get_db_session)):
    result = await session.execute(select(APIKey).where(APIKey.id == key_id))
    api_key = result.scalar_one_or_none()
    if api_key is None:
        raise HTTPException(status_code=404, detail="API key not found")

    key_hash = api_key.key_hash
    await session.delete(api_key)
    await session.commit()
    await invalidate_key_cache(get_redis(), [key_hash])
