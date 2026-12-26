import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from redis.exceptions import RedisError
from sqlalchemy import desc, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from tomato_shared.database import get_db_session
from tomato_shared.models import ABExperiment
from tomato_shared.redis_client import KEY_AB_GLOBAL, KEY_AB_TEAM_PREFIX, get_redis
from tomato_shared.schemas import ActiveABExperiment

router = APIRouter(prefix="/api/ab", tags=["ab-routing"])
logger = logging.getLogger("tomato.control_plane.ab")


class ABExperimentCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    team_id: str | None = None
    is_active: bool = True
    variant_a_name: str = "control"
    variant_a_provider: str = Field(min_length=1)
    variant_a_model: str = Field(min_length=1)
    variant_b_name: str = "treatment"
    variant_b_provider: str = Field(min_length=1)
    variant_b_model: str = Field(min_length=1)
    traffic_split_b: float = Field(default=0.5, ge=0.0, le=1.0)
    sticky_by_user: bool = True


class ABExperimentUpdateRequest(BaseModel):
    is_active: bool | None = None
    traffic_split_b: float | None = Field(default=None, ge=0.0, le=1.0)
    sticky_by_user: bool | None = None
    variant_a_provider: str | None = None
    variant_a_model: str | None = None
    variant_b_provider: str | None = None
    variant_b_model: str | None = None


def _exp_dict(exp: ABExperiment) -> dict[str, Any]:
    return {
        "id": exp.id,
        "name": exp.name,
        "team_id": exp.team_id,
        "is_active": exp.is_active,
        "variant_a": {
            "name": exp.variant_a_name,
            "provider": exp.variant_a_provider,
            "model": exp.variant_a_model,
            "traffic_pct": round((1.0 - exp.traffic_split_b) * 100.0, 1),
        },
        "variant_b": {
            "name": exp.variant_b_name,
            "provider": exp.variant_b_provider,
            "model": exp.variant_b_model,
            "traffic_pct": round(exp.traffic_split_b * 100.0, 1),
        },
        "traffic_split_b": exp.traffic_split_b,
        "sticky_by_user": exp.sticky_by_user,
        "created_at": exp.created_at.isoformat(),
        "updated_at": exp.updated_at.isoformat(),
    }


async def _sync_ab_redis(exp: ABExperiment) -> None:
    key = f"{KEY_AB_TEAM_PREFIX}{exp.team_id}" if exp.team_id else KEY_AB_GLOBAL
    try:
        redis = get_redis()
        if exp.is_active:
            payload = ActiveABExperiment(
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
            await redis.set(key, payload.model_dump_json(), ex=300)
        else:
            await redis.delete(key)
    except RedisError as exc:
        logger.debug("Redis A/B sync skipped: %s", exc)


async def compute_experiment_metrics(
    session: AsyncSession,
    exp: ABExperiment,
) -> dict[str, Any]:
    rows = (
        await session.execute(
            text(
                """
                SELECT
                    ab_variant AS variant,
                    COUNT(*)::int AS requests,
                    COUNT(*) FILTER (WHERE status_code < 400)::int AS ok_count,
                    COUNT(*) FILTER (WHERE status_code >= 400)::int AS error_count,
                    COUNT(*) FILTER (WHERE fallback_used)::int AS fallback_count,
                    COUNT(*) FILTER (WHERE cache_hit)::int AS cache_hits,
                    COALESCE(AVG(latency_ms), 0.0)::float AS avg_latency_ms,
                    COALESCE(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY latency_ms), 0.0)::float
                        AS p50_latency_ms,
                    COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0.0)::float
                        AS p95_latency_ms,
                    COALESCE(SUM(cost_inr), 0.0)::float AS total_cost_inr,
                    COALESCE(AVG(cost_inr), 0.0)::float AS avg_cost_inr,
                    COALESCE(AVG(total_tokens), 0.0)::float AS avg_tokens
                FROM traces
                WHERE ab_experiment_id = :exp_id
                GROUP BY ab_variant
                ORDER BY ab_variant ASC
                """
            ),
            {"exp_id": exp.id},
        )
    ).mappings().all()

    total_reqs = sum(int(r["requests"]) for r in rows)
    variants: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    for r in rows:
        n = int(r["requests"])
        entry = {
            "variant": r["variant"] or "unknown",
            "requests": n,
            "traffic_share_pct": round((n / total_reqs) * 100.0, 2) if total_reqs else 0.0,
            "success_rate": round(int(r["ok_count"]) / n, 4) if n else 0.0,
            "error_rate": round(int(r["error_count"]) / n, 4) if n else 0.0,
            "fallback_rate": round(int(r["fallback_count"]) / n, 4) if n else 0.0,
            "cache_hit_rate": round(int(r["cache_hits"]) / n, 4) if n else 0.0,
            "avg_latency_ms": round(float(r["avg_latency_ms"]), 2),
            "p50_latency_ms": round(float(r["p50_latency_ms"]), 2),
            "p95_latency_ms": round(float(r["p95_latency_ms"]), 2),
            "total_cost_inr": round(float(r["total_cost_inr"]), 6),
            "avg_cost_inr": round(float(r["avg_cost_inr"]), 6),
            "avg_tokens": round(float(r["avg_tokens"]), 1),
        }
        variants.append(entry)
        by_name[entry["variant"]] = entry

    va = by_name.get(exp.variant_a_name)
    vb = by_name.get(exp.variant_b_name)
    recommendation = "Collecting traffic across both variants."
    if va and vb:
        lat_diff = round(vb["p95_latency_ms"] - va["p95_latency_ms"], 2)
        cost_diff = round(vb["avg_cost_inr"] - va["avg_cost_inr"], 6)
        if vb["error_rate"] < va["error_rate"]:
            recommendation = (
                f"Variant '{exp.variant_b_name}' has lower error rate "
                f"({vb['error_rate']*100:.1f}% vs {va['error_rate']*100:.1f}%)."
            )
        elif vb["avg_cost_inr"] <= va["avg_cost_inr"] and vb["p95_latency_ms"] <= va["p95_latency_ms"]:
            recommendation = (
                f"Variant '{exp.variant_b_name}' dominates on both cost "
                f"(Δ₹{cost_diff:+.6f}/req) and p95 latency ({lat_diff:+.2f} ms)."
            )
        elif va["avg_cost_inr"] <= vb["avg_cost_inr"] and va["p95_latency_ms"] <= vb["p95_latency_ms"]:
            recommendation = (
                f"Variant '{exp.variant_a_name}' outperforms '{exp.variant_b_name}' "
                f"on cost and p95 latency."
            )
        else:
            recommendation = (
                f"Tradeoff: '{exp.variant_b_name}' latency Δ={lat_diff:+.2f} ms, "
                f"cost Δ=₹{cost_diff:+.6f}/req vs '{exp.variant_a_name}'."
            )

    return {
        "experiment": _exp_dict(exp),
        "total_requests": total_reqs,
        "variants": variants,
        "recommendation": recommendation,
    }


@router.post("/experiments", status_code=status.HTTP_201_CREATED)
async def create_ab_experiment(
    payload: ABExperimentCreateRequest,
    session: AsyncSession = Depends(get_db_session),
):
    existing = (
        await session.execute(select(ABExperiment).where(ABExperiment.name == payload.name))
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(status_code=409, detail=f"Experiment '{payload.name}' already exists.")

    exp = ABExperiment(**payload.model_dump())
    session.add(exp)
    await session.commit()
    await session.refresh(exp)
    await _sync_ab_redis(exp)
    return _exp_dict(exp)


@router.get("/experiments")
async def list_ab_experiments(session: AsyncSession = Depends(get_db_session)):
    rows = (
        await session.execute(select(ABExperiment).order_by(desc(ABExperiment.created_at)))
    ).scalars().all()
    out: list[dict[str, Any]] = []
    for exp in rows:
        metrics = await compute_experiment_metrics(session, exp)
        out.append(metrics)
    return out


@router.get("/experiments/{experiment_id}/metrics")
async def get_ab_experiment_metrics(
    experiment_id: str,
    session: AsyncSession = Depends(get_db_session),
):
    exp = await session.get(ABExperiment, experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail="A/B experiment not found.")
    return await compute_experiment_metrics(session, exp)


@router.patch("/experiments/{experiment_id}")
async def update_ab_experiment(
    experiment_id: str,
    payload: ABExperimentUpdateRequest,
    session: AsyncSession = Depends(get_db_session),
):
    exp = await session.get(ABExperiment, experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail="A/B experiment not found.")

    for field, val in payload.model_dump(exclude_unset=True).items():
        setattr(exp, field, val)
    await session.commit()
    await session.refresh(exp)
    await _sync_ab_redis(exp)
    return _exp_dict(exp)


@router.delete("/experiments/{experiment_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_ab_experiment(
    experiment_id: str,
    session: AsyncSession = Depends(get_db_session),
):
    exp = await session.get(ABExperiment, experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail="A/B experiment not found.")
    team_id = exp.team_id
    await session.delete(exp)
    await session.commit()
    try:
        key = f"{KEY_AB_TEAM_PREFIX}{team_id}" if team_id else KEY_AB_GLOBAL
        await get_redis().delete(key)
    except RedisError:
        pass
