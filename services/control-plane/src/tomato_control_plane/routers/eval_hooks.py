import logging
import uuid

from fastapi import APIRouter, Body, Depends, HTTPException, status
from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import AsyncSession
from tomato_shared.auth import build_auth_context, cache_key_context, generate_api_key
from tomato_shared.config import get_settings
from tomato_shared.database import get_db_session
from tomato_shared.models import APIKey, Team
from tomato_shared.pricing import MODEL_CATALOG
from tomato_shared.redis_client import get_redis
from tomato_shared.schemas import (
    EvalProvidersResponse,
    EvalTeamCreateRequest,
    EvalTeamCreateResponse,
)

router = APIRouter(prefix="/api", tags=["eval-hooks"])
logger = logging.getLogger("tomato.control_plane.eval")


def _require_eval_hooks_enabled() -> None:
    if not get_settings().enable_eval_hooks:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Eval test hooks are disabled (set ENABLE_EVAL_HOOKS=true to enable).",
        )


@router.post("/eval/team", response_model=EvalTeamCreateResponse)
async def eval_create_team(
    payload: EvalTeamCreateRequest | None = Body(default=None),
    session: AsyncSession = Depends(get_db_session),
):
    """
    Automated test contract:
    POST /api/eval/team with optional {"rpm", "budget_inr", "blocked_topics"}
    creates a team with one key and returns {"api_key"}.
    """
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
        logger.debug("Redis eval key cache warm skipped: %s", exc)

    return EvalTeamCreateResponse(api_key=raw_key, team_id=team.id)


@router.get("/eval/providers", response_model=EvalProvidersResponse)
async def eval_list_providers():
    """
    Automated test contract:
    GET /api/eval/providers returns {"providers": ["<name>", ...]} matching the
    exact provider names accepted by X-Tomato-Chaos: fail-provider=<name>.
    """
    _require_eval_hooks_enabled()
    return EvalProvidersResponse(providers=get_settings().configured_providers())


@router.get("/providers/catalog")
async def get_provider_catalog():
    """Control Plane catalog of configured providers, models, and INR pricing."""
    settings = get_settings()
    enabled = set(settings.configured_providers())
    models = [
        {
            "provider": m.provider,
            "model_id": m.model_id,
            "input_inr_per_1m": round(m.input_usd_per_1m * settings.usd_to_inr_rate, 2),
            "output_inr_per_1m": round(m.output_usd_per_1m * settings.usd_to_inr_rate, 2),
            "quality_score": m.quality_score,
            "baseline_latency_ms": m.baseline_latency_ms,
            "enabled": m.provider in enabled,
        }
        for m in MODEL_CATALOG
        if m.provider in enabled or m.provider != "mock"
    ]
    return {
        "configured_providers": settings.configured_providers(),
        "usd_to_inr_rate": settings.usd_to_inr_rate,
        "models": models,
    }
