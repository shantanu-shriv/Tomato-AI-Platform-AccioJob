import hashlib
import logging
import random
import time
from dataclasses import dataclass

from redis.exceptions import RedisError
from sqlalchemy import desc, select
from tomato_shared.database import get_session_factory
from tomato_shared.models import ABExperiment
from tomato_shared.redis_client import KEY_AB_GLOBAL, KEY_AB_TEAM_PREFIX, get_redis
from tomato_shared.schemas import ActiveABExperiment

logger = logging.getLogger("tomato.resilience.ab")

_AB_L1: dict[str, tuple[float, ActiveABExperiment | None]] = {}
_AB_L1_TTL_SECONDS = 1.0


@dataclass(frozen=True)
class ABAssignment:
    experiment_id: str
    experiment_name: str
    variant_name: str
    provider: str
    model: str


def clear_ab_l1_cache() -> None:
    _AB_L1.clear()


def _to_active(exp: ABExperiment) -> ActiveABExperiment:
    return ActiveABExperiment(
        id=exp.id,
        name=exp.name,
        team_id=exp.team_id,
        variant_a_name=exp.variant_a_name,
        variant_a_provider=exp.variant_a_provider,
        variant_a_model=exp.variant_a_model,
        variant_b_name=exp.variant_b_name,
        variant_b_provider=exp.variant_b_provider,
        variant_b_model=exp.variant_b_model,
        traffic_split_b=exp.traffic_split_b,
        sticky_by_user=exp.sticky_by_user,
    )


async def resolve_active_ab_experiment(team_id: str) -> ActiveABExperiment | None:
    """
    Resolve an active A/B routing experiment for `team_id` (or global fallback)
    using Redis L1 + short in-process mirror so hot path stays < 0.2 ms.
    """
    now = time.monotonic()
    cached = _AB_L1.get(team_id)
    if cached and now < cached[0]:
        return cached[1]

    redis = get_redis()
    team_key = f"{KEY_AB_TEAM_PREFIX}{team_id}"
    try:
        r_team, r_global = await redis.mget(team_key, KEY_AB_GLOBAL)
        if r_team and r_team != "NONE":
            exp = ActiveABExperiment.model_validate_json(r_team)
            _AB_L1[team_id] = (now + _AB_L1_TTL_SECONDS, exp)
            return exp
        if r_global and r_global != "NONE":
            exp = ActiveABExperiment.model_validate_json(r_global)
            _AB_L1[team_id] = (now + _AB_L1_TTL_SECONDS, exp)
            return exp
        if r_team == "NONE" and r_global == "NONE":
            _AB_L1[team_id] = (now + _AB_L1_TTL_SECONDS, None)
            return None
    except RedisError as exc:
        logger.debug("Redis A/B lookup skipped: %s", exc)

    # DB fallback on cache cold start
    try:
        async with get_session_factory()() as session:
            row = (
                await session.execute(
                    select(ABExperiment)
                    .where(ABExperiment.is_active.is_(True), ABExperiment.team_id == team_id)
                    .order_by(desc(ABExperiment.updated_at))
                    .limit(1)
                )
            ).scalar_one_or_none()
            if row is None:
                row = (
                    await session.execute(
                        select(ABExperiment)
                        .where(ABExperiment.is_active.is_(True), ABExperiment.team_id.is_(None))
                        .order_by(desc(ABExperiment.updated_at))
                        .limit(1)
                    )
                ).scalar_one_or_none()
    except Exception as exc:  # noqa: BLE001
        logger.debug("DB A/B lookup skipped: %s", exc)
        return None

    active = _to_active(row) if row is not None else None
    _AB_L1[team_id] = (now + _AB_L1_TTL_SECONDS, active)
    try:
        if active is not None:
            key = team_key if active.team_id == team_id else KEY_AB_GLOBAL
            await redis.set(key, active.model_dump_json(), ex=60)
        else:
            pipe = redis.pipeline(transaction=False)
            pipe.set(team_key, "NONE", ex=30)
            pipe.set(KEY_AB_GLOBAL, "NONE", ex=30)
            await pipe.execute()
    except RedisError:
        pass
    return active


def select_ab_variant(
    exp: ActiveABExperiment,
    user_key: str | None = None,
) -> ABAssignment:
    """
    Assign Variant A or Variant B based on `traffic_split_b`.
    When `sticky_by_user` is enabled and `user_key` is provided, uses deterministic
    SHA-256 bucketing so the same user consistently receives the same variant.
    """
    split_b = max(0.0, min(1.0, float(exp.traffic_split_b)))
    if exp.sticky_by_user and user_key:
        digest = hashlib.sha256(f"{exp.id}:{user_key}".encode()).digest()
        bucket = int.from_bytes(digest[:4], "big") / float(2**32)
    else:
        bucket = random.random()

    if bucket < split_b:
        return ABAssignment(
            experiment_id=exp.id,
            experiment_name=exp.name,
            variant_name=exp.variant_b_name,
            provider=exp.variant_b_provider,
            model=exp.variant_b_model,
        )
    return ABAssignment(
        experiment_id=exp.id,
        experiment_name=exp.name,
        variant_name=exp.variant_a_name,
        provider=exp.variant_a_provider,
        model=exp.variant_a_model,
    )
