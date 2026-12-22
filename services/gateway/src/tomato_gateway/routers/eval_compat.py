import logging
import uuid

from fastapi import APIRouter, Body, Depends, HTTPException, status
from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import AsyncSession
from tomato_shared.auth import build_auth_context, cache_key_context, generate_api_key
from tomato_shared.config import get_settings
from tomato_shared.database import get_db_session
from tomato_shared.models import APIKey, Team
from tomato_shared.redis_client import get_redis
from tomato_shared.schemas import (
    EvalProvidersResponse,
    EvalTeamCreateRequest,
    EvalTeamCreateResponse,
)

from tomato_gateway.providers import get_provider_registry

router = APIRouter(prefix="/api", tags=["eval-hooks"])
logger = logging.getLogger("tomato.gateway.eval")


def _require_eval_hooks_enabled() -> None:
    if not get_settings().enable_eval_hooks:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Eval test hooks are disabled.",
        )


@router.post("/eval/team", response_model=EvalTeamCreateResponse)
async def eval_create_team(
    payload: EvalTeamCreateRequest | None = Body(default=None),
    session: AsyncSession = Depends(get_db_session),
):
    _require_eval_hooks_enabled()
    req = payload or EvalTeamCreateRequest()

    rpm = req.rpm if req.rpm is not None else 60
    budget_inr = req.budget_inr if req.budget_inr is not None else 500.0
    blocked_topics = list(req.blocked_topics) if req.blocked_topics is not None else []
    routing_policy = req.routing_policy or "cheapest"

    team = Team(
        name=f"eval-team-{uuid.uuid4().hex[:10]}",
        routing_policy=routing_policy,
        budget_inr=budget_inr,
        blocked_topics=blocked_topics,
    )
    session.add(team)
    await session.flush()

    raw_key, key_prefix, key_hash = generate_api_key()
    api_key = APIKey(
        team_id=team.id,
        name="eval-key",
        key_prefix=key_prefix,
        key_hash=key_hash,
        rpm_limit=rpm,
        is_active=True,
    )
    session.add(api_key)
    await session.commit()
    await session.refresh(team)
    await session.refresh(api_key)

    try:
        await cache_key_context(get_redis(), key_hash, build_auth_context(team, api_key))
    except RedisError as exc:
        logger.debug("Redis eval key warm skipped: %s", exc)

    return EvalTeamCreateResponse(api_key=raw_key, team_id=team.id)


@router.get("/eval/providers", response_model=EvalProvidersResponse)
async def eval_list_providers():
    _require_eval_hooks_enabled()
    return EvalProvidersResponse(providers=get_provider_registry().provider_names())
