from datetime import timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from redis.exceptions import RedisError
from sqlalchemy import desc, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from tomato_shared.config import get_settings
from tomato_shared.database import get_db_session
from tomato_shared.models import Team, TraceRecord, utcnow
from tomato_shared.redis_client import KEY_CB_PREFIX, KEY_LATENCY_PREFIX, get_redis

router = APIRouter(prefix="/api", tags=["observability"])


def _trace_to_dict(t: TraceRecord, team_name: str | None = None) -> dict[str, Any]:
    return {
        "id": t.id,
        "trace_id": t.trace_id,
        "request_id": t.request_id,
        "created_at": t.created_at.isoformat(),
        "team_id": t.team_id,
        "team_name": team_name or t.team_id,
        "api_key_id": t.api_key_id,
        "route": t.route,
        "routing_policy": t.routing_policy,
        "requested_model": t.requested_model,
        "resolved_model": t.resolved_model,
        "provider": t.provider,
        "prompt_tokens": t.prompt_tokens,
        "completion_tokens": t.completion_tokens,
        "total_tokens": t.total_tokens,
        "cost_inr": round(float(t.cost_inr), 6),
        "latency_ms": round(float(t.latency_ms), 2),
        "provider_latency_ms": round(float(t.provider_latency_ms), 2),
        "gateway_overhead_ms": round(float(t.gateway_overhead_ms), 2),
        "status_code": t.status_code,
        "error_type": t.error_type,
        "error_message": t.error_message,
        "is_stream": t.is_stream,
        "cache_hit": t.cache_hit,
        "cache_similarity": t.cache_similarity,
        "fallback_used": t.fallback_used,
        "failed_providers": list(t.failed_providers or []),
        "pii_redacted_types": list(t.pii_redacted_types or []),
        "guardrail_blocked": t.guardrail_blocked,
        "blocked_topic": t.blocked_topic,
        "repair_retry_used": t.repair_retry_used,
        "repair_succeeded": t.repair_succeeded,
        "prompt_name": t.prompt_name,
        "prompt_version": t.prompt_version,
        "is_shadow": t.is_shadow,
        "ab_experiment_id": t.ab_experiment_id,
        "ab_variant": t.ab_variant,
        "request_preview": t.request_preview,
        "response_preview": t.response_preview,
        "tool_calls_count": t.tool_calls_count,
    }


async def _get_provider_health() -> list[dict[str, Any]]:
    settings = get_settings()
    providers = settings.configured_providers()
    health: list[dict[str, Any]] = []
    redis = get_redis()
    for p in providers:
        state = "closed"
        failures = 0
        ewma_ms = None
        try:
            cb_raw = await redis.hgetall(f"{KEY_CB_PREFIX}{p}")
            lat_raw = await redis.get(f"{KEY_LATENCY_PREFIX}{p}")
            if cb_raw:
                failures = int(cb_raw.get("failures", 0))
                if failures >= settings.cb_failure_threshold and cb_raw.get("opened_at"):
                    state = "open"
            if lat_raw is not None:
                ewma_ms = round(float(lat_raw), 2)
        except RedisError:
            pass
        health.append(
            {
                "provider": p,
                "circuit_state": state,
                "consecutive_failures": failures,
                "ewma_latency_ms": ewma_ms,
            }
        )
    return health


@router.get("/observability/summary")
async def get_observability_summary(
    hours: int = Query(default=24, ge=1, le=720),
    team_id: str | None = None,
    session: AsyncSession = Depends(get_db_session),
):
    since = utcnow() - timedelta(hours=hours)
    params: dict[str, Any] = {"since": since}
    team_filter_sql = ""
    if team_id:
        team_filter_sql = " AND t.team_id = :team_id"
        params["team_id"] = team_id

    overall_row = (
        await session.execute(
            text(
                f"""
                SELECT
                    COUNT(*)::int AS total_requests,
                    COUNT(*) FILTER (WHERE t.status_code >= 400)::int AS error_count,
                    COALESCE(SUM(t.cost_inr), 0.0)::float AS total_cost_inr,
                    COALESCE(SUM(t.total_tokens), 0)::bigint AS total_tokens,
                    COALESCE(SUM(t.prompt_tokens), 0)::bigint AS prompt_tokens,
                    COALESCE(SUM(t.completion_tokens), 0)::bigint AS completion_tokens,
                    COUNT(*) FILTER (WHERE t.cache_hit)::int AS cache_hits,
                    COUNT(*) FILTER (WHERE t.fallback_used)::int AS fallback_count,
                    COUNT(*) FILTER (WHERE jsonb_array_length(t.pii_redacted_types) > 0)::int
                        AS pii_redacted_count,
                    COUNT(*) FILTER (WHERE t.guardrail_blocked)::int AS guardrail_blocked_count,
                    COUNT(*) FILTER (WHERE t.repair_retry_used)::int AS repair_retry_count,
                    COALESCE(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY t.latency_ms), 0.0)::float
                        AS p50_latency_ms,
                    COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY t.latency_ms), 0.0)::float
                        AS p95_latency_ms,
                    COALESCE(AVG(t.latency_ms), 0.0)::float AS avg_latency_ms,
                    COALESCE(
                        PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY t.gateway_overhead_ms), 0.0
                    )::float AS p50_gateway_overhead_ms,
                    COALESCE(
                        PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY t.gateway_overhead_ms), 0.0
                    )::float AS p95_gateway_overhead_ms
                FROM traces t
                WHERE t.created_at >= :since {team_filter_sql}
                """
            ),
            params,
        )
    ).mappings().one()

    total_requests = int(overall_row["total_requests"])
    error_count = int(overall_row["error_count"])
    cache_hits = int(overall_row["cache_hits"])
    fallback_count = int(overall_row["fallback_count"])

    team_rows = (
        await session.execute(
            text(
                f"""
                SELECT
                    t.team_id,
                    COALESCE(tm.name, t.team_id) AS team_name,
                    COUNT(*)::int AS requests,
                    COUNT(*) FILTER (WHERE t.status_code >= 400)::int AS errors,
                    COALESCE(SUM(t.total_tokens), 0)::bigint AS total_tokens,
                    COALESCE(SUM(t.cost_inr), 0.0)::float AS cost_inr,
                    COUNT(*) FILTER (WHERE t.cache_hit)::int AS cache_hits,
                    COALESCE(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY t.latency_ms), 0.0)::float
                        AS p50_latency_ms,
                    COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY t.latency_ms), 0.0)::float
                        AS p95_latency_ms
                FROM traces t
                LEFT JOIN teams tm ON tm.id = t.team_id
                WHERE t.created_at >= :since {team_filter_sql}
                GROUP BY t.team_id, tm.name
                ORDER BY cost_inr DESC, requests DESC
                """
            ),
            params,
        )
    ).mappings().all()

    spend_by_team = [
        {
            "team_id": r["team_id"],
            "team_name": r["team_name"],
            "requests": int(r["requests"]),
            "errors": int(r["errors"]),
            "error_rate": round(int(r["errors"]) / int(r["requests"]), 4) if r["requests"] else 0.0,
            "total_tokens": int(r["total_tokens"]),
            "cost_inr": round(float(r["cost_inr"]), 6),
            "cache_hit_rate": (
                round(int(r["cache_hits"]) / int(r["requests"]), 4) if r["requests"] else 0.0
            ),
            "p50_latency_ms": round(float(r["p50_latency_ms"]), 2),
            "p95_latency_ms": round(float(r["p95_latency_ms"]), 2),
        }
        for r in team_rows
    ]

    provider_rows = (
        await session.execute(
            text(
                f"""
                SELECT
                    COALESCE(t.provider, 'none') AS provider,
                    COUNT(*)::int AS requests,
                    COUNT(*) FILTER (WHERE t.status_code >= 400)::int AS errors,
                    COALESCE(SUM(t.total_tokens), 0)::bigint AS total_tokens,
                    COALESCE(SUM(t.cost_inr), 0.0)::float AS cost_inr,
                    COALESCE(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY t.latency_ms), 0.0)::float
                        AS p50_latency_ms,
                    COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY t.latency_ms), 0.0)::float
                        AS p95_latency_ms
                FROM traces t
                WHERE t.created_at >= :since {team_filter_sql}
                GROUP BY COALESCE(t.provider, 'none')
                ORDER BY requests DESC
                """
            ),
            params,
        )
    ).mappings().all()

    by_provider = [
        {
            "provider": r["provider"],
            "requests": int(r["requests"]),
            "errors": int(r["errors"]),
            "error_rate": round(int(r["errors"]) / int(r["requests"]), 4) if r["requests"] else 0.0,
            "total_tokens": int(r["total_tokens"]),
            "cost_inr": round(float(r["cost_inr"]), 6),
            "p50_latency_ms": round(float(r["p50_latency_ms"]), 2),
            "p95_latency_ms": round(float(r["p95_latency_ms"]), 2),
        }
        for r in provider_rows
    ]

    ts_rows = (
        await session.execute(
            text(
                f"""
                SELECT
                    date_trunc('hour', t.created_at) AS bucket,
                    COUNT(*)::int AS requests,
                    COUNT(*) FILTER (WHERE t.status_code >= 400)::int AS errors,
                    COALESCE(SUM(t.cost_inr), 0.0)::float AS cost_inr,
                    COALESCE(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY t.latency_ms), 0.0)::float
                        AS p50_latency_ms,
                    COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY t.latency_ms), 0.0)::float
                        AS p95_latency_ms
                FROM traces t
                WHERE t.created_at >= :since {team_filter_sql}
                GROUP BY bucket
                ORDER BY bucket ASC
                """
            ),
            params,
        )
    ).mappings().all()

    timeseries = [
        {
            "bucket": r["bucket"].isoformat(),
            "requests": int(r["requests"]),
            "errors": int(r["errors"]),
            "cost_inr": round(float(r["cost_inr"]), 6),
            "p50_latency_ms": round(float(r["p50_latency_ms"]), 2),
            "p95_latency_ms": round(float(r["p95_latency_ms"]), 2),
        }
        for r in ts_rows
    ]

    return {
        "window_hours": hours,
        "total_requests": total_requests,
        "error_count": error_count,
        "error_rate": round(error_count / total_requests, 4) if total_requests else 0.0,
        "p50_latency_ms": round(float(overall_row["p50_latency_ms"]), 2),
        "p95_latency_ms": round(float(overall_row["p95_latency_ms"]), 2),
        "avg_latency_ms": round(float(overall_row["avg_latency_ms"]), 2),
        "p50_gateway_overhead_ms": round(float(overall_row["p50_gateway_overhead_ms"]), 2),
        "p95_gateway_overhead_ms": round(float(overall_row["p95_gateway_overhead_ms"]), 2),
        "total_cost_inr": round(float(overall_row["total_cost_inr"]), 6),
        "total_tokens": int(overall_row["total_tokens"]),
        "prompt_tokens": int(overall_row["prompt_tokens"]),
        "completion_tokens": int(overall_row["completion_tokens"]),
        "cache_hits": cache_hits,
        "cache_hit_rate": round(cache_hits / total_requests, 4) if total_requests else 0.0,
        "fallback_count": fallback_count,
        "fallback_rate": round(fallback_count / total_requests, 4) if total_requests else 0.0,
        "pii_redacted_count": int(overall_row["pii_redacted_count"]),
        "guardrail_blocked_count": int(overall_row["guardrail_blocked_count"]),
        "repair_retry_count": int(overall_row["repair_retry_count"]),
        "spend_by_team": spend_by_team,
        "by_provider": by_provider,
        "timeseries": timeseries,
        "provider_health": await _get_provider_health(),
    }


@router.get("/traces")
async def list_traces(
    team_id: str | None = None,
    trace_id: str | None = None,
    provider: str | None = None,
    status_code: int | None = None,
    cache_hit: bool | None = None,
    fallback_used: bool | None = None,
    guardrail_blocked: bool | None = None,
    is_error: bool | None = None,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    session: AsyncSession = Depends(get_db_session),
):
    conditions = []
    if team_id:
        conditions.append(TraceRecord.team_id == team_id)
    if trace_id:
        conditions.append(TraceRecord.trace_id == trace_id)
    if provider:
        conditions.append(TraceRecord.provider == provider)
    if status_code is not None:
        conditions.append(TraceRecord.status_code == status_code)
    if cache_hit is not None:
        conditions.append(TraceRecord.cache_hit == cache_hit)
    if fallback_used is not None:
        conditions.append(TraceRecord.fallback_used == fallback_used)
    if guardrail_blocked is not None:
        conditions.append(TraceRecord.guardrail_blocked == guardrail_blocked)
    if is_error is True:
        conditions.append(TraceRecord.status_code >= 400)
    elif is_error is False:
        conditions.append(TraceRecord.status_code < 400)

    count_stmt = select(func.count(TraceRecord.id))
    query_stmt = (
        select(TraceRecord, Team.name)
        .outerjoin(Team, Team.id == TraceRecord.team_id)
        .order_by(desc(TraceRecord.created_at))
        .limit(limit)
        .offset(offset)
    )
    for cond in conditions:
        count_stmt = count_stmt.where(cond)
        query_stmt = query_stmt.where(cond)

    total = int((await session.execute(count_stmt)).scalar_one())
    rows = (await session.execute(query_stmt)).all()

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [_trace_to_dict(trace, team_name) for trace, team_name in rows],
    }


@router.get("/traces/{trace_id}")
async def get_trace_by_id(
    trace_id: str,
    session: AsyncSession = Depends(get_db_session),
):
    rows = (
        await session.execute(
            select(TraceRecord, Team.name)
            .outerjoin(Team, Team.id == TraceRecord.team_id)
            .where(TraceRecord.trace_id == trace_id)
            .order_by(TraceRecord.created_at.asc())
        )
    ).all()
    if not rows:
        raise HTTPException(status_code=404, detail="Trace not found")
    return {
        "trace_id": trace_id,
        "span_count": len(rows),
        "spans": [_trace_to_dict(t, team_name) for t, team_name in rows],
    }
