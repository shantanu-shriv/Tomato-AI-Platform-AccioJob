from datetime import timedelta
from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import desc, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from tomato_shared.database import get_db_session
from tomato_shared.models import ShadowComparison, Team, utcnow

router = APIRouter(prefix="/api/shadow", tags=["shadow-traffic"])


@router.get("/report")
async def get_shadow_comparison_report(
    team_id: str | None = None,
    hours: int = Query(default=168, ge=1, le=720),
    limit: int = Query(default=30, ge=1, le=200),
    session: AsyncSession = Depends(get_db_session),
):
    since = utcnow() - timedelta(hours=hours)
    params: dict[str, Any] = {"since": since}
    team_sql = ""
    if team_id:
        team_sql = " AND s.team_id = :team_id"
        params["team_id"] = team_id

    pair_rows = (
        await session.execute(
            text(
                f"""
                SELECT
                    s.primary_provider,
                    s.primary_model,
                    s.shadow_provider,
                    s.shadow_model,
                    COUNT(*)::int AS samples,
                    COUNT(*) FILTER (WHERE s.primary_status_code < 400)::int AS primary_ok,
                    COUNT(*) FILTER (WHERE s.shadow_status_code < 400)::int AS shadow_ok,
                    COALESCE(AVG(s.primary_latency_ms), 0.0)::float AS avg_primary_latency_ms,
                    COALESCE(AVG(s.shadow_latency_ms), 0.0)::float AS avg_shadow_latency_ms,
                    COALESCE(AVG(s.latency_delta_ms), 0.0)::float AS avg_latency_delta_ms,
                    COALESCE(SUM(s.primary_cost_inr), 0.0)::float AS total_primary_cost_inr,
                    COALESCE(SUM(s.shadow_cost_inr), 0.0)::float AS total_shadow_cost_inr,
                    COALESCE(SUM(s.cost_delta_inr), 0.0)::float AS total_cost_delta_inr,
                    COALESCE(AVG(s.semantic_similarity), 0.0)::float AS avg_semantic_similarity,
                    COUNT(*) FILTER (WHERE s.semantic_similarity >= 0.85)::int AS high_agreement_count
                FROM shadow_comparisons s
                WHERE s.created_at >= :since {team_sql}
                GROUP BY s.primary_provider, s.primary_model, s.shadow_provider, s.shadow_model
                ORDER BY samples DESC
                """
            ),
            params,
        )
    ).mappings().all()

    pairs: list[dict[str, Any]] = []
    for r in pair_rows:
        n = int(r["samples"])
        p_cost = float(r["total_primary_cost_inr"])
        s_cost = float(r["total_shadow_cost_inr"])
        savings_pct = round(((p_cost - s_cost) / p_cost) * 100.0, 2) if p_cost > 0 else 0.0
        pairs.append(
            {
                "primary_provider": r["primary_provider"],
                "primary_model": r["primary_model"],
                "shadow_provider": r["shadow_provider"],
                "shadow_model": r["shadow_model"],
                "samples": n,
                "primary_success_rate": round(int(r["primary_ok"]) / n, 4) if n else 0.0,
                "shadow_success_rate": round(int(r["shadow_ok"]) / n, 4) if n else 0.0,
                "avg_primary_latency_ms": round(float(r["avg_primary_latency_ms"]), 2),
                "avg_shadow_latency_ms": round(float(r["avg_shadow_latency_ms"]), 2),
                "avg_latency_delta_ms": round(float(r["avg_latency_delta_ms"]), 2),
                "total_primary_cost_inr": round(p_cost, 6),
                "total_shadow_cost_inr": round(s_cost, 6),
                "total_cost_delta_inr": round(float(r["total_cost_delta_inr"]), 6),
                "cost_savings_pct": savings_pct,
                "avg_semantic_similarity": round(float(r["avg_semantic_similarity"]), 4),
                "high_agreement_rate": round(int(r["high_agreement_count"]) / n, 4) if n else 0.0,
            }
        )

    stmt = (
        select(ShadowComparison, Team.name)
        .outerjoin(Team, Team.id == ShadowComparison.team_id)
        .where(ShadowComparison.created_at >= since)
        .order_by(desc(ShadowComparison.created_at))
        .limit(limit)
    )
    if team_id:
        stmt = stmt.where(ShadowComparison.team_id == team_id)

    recent_rows = (await session.execute(stmt)).all()
    recent = [
        {
            "id": sc.id,
            "trace_id": sc.trace_id,
            "team_id": sc.team_id,
            "team_name": team_name or sc.team_id,
            "primary_provider": sc.primary_provider,
            "primary_model": sc.primary_model,
            "primary_latency_ms": round(sc.primary_latency_ms, 2),
            "primary_cost_inr": round(sc.primary_cost_inr, 6),
            "primary_status_code": sc.primary_status_code,
            "shadow_provider": sc.shadow_provider,
            "shadow_model": sc.shadow_model,
            "shadow_latency_ms": round(sc.shadow_latency_ms, 2),
            "shadow_cost_inr": round(sc.shadow_cost_inr, 6),
            "shadow_status_code": sc.shadow_status_code,
            "semantic_similarity": sc.semantic_similarity,
            "latency_delta_ms": round(sc.latency_delta_ms, 2),
            "cost_delta_inr": round(sc.cost_delta_inr, 6),
            "primary_preview": sc.primary_preview,
            "shadow_preview": sc.shadow_preview,
            "error": sc.error,
            "created_at": sc.created_at.isoformat(),
        }
        for sc, team_name in recent_rows
    ]

    return {
        "window_hours": hours,
        "total_comparisons": sum(p["samples"] for p in pairs),
        "pairs": pairs,
        "recent": recent,
    }
