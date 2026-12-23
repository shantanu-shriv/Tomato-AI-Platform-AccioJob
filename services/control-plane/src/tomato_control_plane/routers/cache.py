from fastapi import APIRouter, Depends
from redis.exceptions import RedisError
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from tomato_shared.database import get_db_session
from tomato_shared.models import SemanticCacheEntry, Team, utcnow
from tomato_shared.redis_client import KEY_CACHE_STATS_PREFIX, get_redis

router = APIRouter(prefix="/api/cache", tags=["semantic-cache"])


async def _read_stats(scope: str) -> dict:
    hits = 0
    misses = 0
    try:
        raw = await get_redis().hgetall(f"{KEY_CACHE_STATS_PREFIX}{scope}")
        hits = int(raw.get("hits", 0))
        misses = int(raw.get("misses", 0))
    except RedisError:
        pass
    total = hits + misses
    return {
        "hits": hits,
        "misses": misses,
        "total": total,
        "hit_rate": round(hits / total, 4) if total > 0 else 0.0,
    }


@router.get("/stats")
async def get_semantic_cache_stats(
    team_id: str | None = None,
    session: AsyncSession = Depends(get_db_session),
):
    now = utcnow()
    if team_id:
        stats = await _read_stats(team_id)
        active_count = (
            await session.execute(
                select(func.count(SemanticCacheEntry.id)).where(
                    SemanticCacheEntry.team_id == team_id,
                    SemanticCacheEntry.expires_at > now,
                )
            )
        ).scalar_one()
        return {"team_id": team_id, "active_entries": int(active_count), **stats}

    global_stats = await _read_stats("global")
    total_active = (
        await session.execute(
            select(func.count(SemanticCacheEntry.id)).where(
                SemanticCacheEntry.expires_at > now
            )
        )
    ).scalar_one()

    teams = (await session.execute(select(Team))).scalars().all()
    by_team: list[dict] = []
    for team in teams:
        t_stats = await _read_stats(team.id)
        if t_stats["total"] > 0:
            by_team.append(
                {
                    "team_id": team.id,
                    "team_name": team.name,
                    "threshold": team.cache_similarity_threshold,
                    "ttl_seconds": team.cache_ttl_seconds,
                    **t_stats,
                }
            )

    return {
        "global": {**global_stats, "active_entries": int(total_active)},
        "by_team": by_team,
    }


@router.delete("/{team_id}")
async def flush_team_semantic_cache(
    team_id: str,
    session: AsyncSession = Depends(get_db_session),
):
    res = await session.execute(
        delete(SemanticCacheEntry).where(SemanticCacheEntry.team_id == team_id)
    )
    await session.commit()
    try:
        await get_redis().delete(f"{KEY_CACHE_STATS_PREFIX}{team_id}")
    except RedisError:
        pass
    return {"team_id": team_id, "deleted_entries": int(res.rowcount or 0)}
