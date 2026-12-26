from datetime import datetime, timedelta
from typing import Any

from redis.exceptions import RedisError
from sqlalchemy import desc, select, text
from sqlalchemy.orm import selectinload
from tomato_shared.config import get_settings
from tomato_shared.database import get_session_factory
from tomato_shared.models import (
    ABExperiment,
    EvalRun,
    Prompt,
    PromptVersion,
    Team,
    TraceRecord,
    utcnow,
)
from tomato_shared.prompts import ResolvedPrompt, cache_live_prompt
from tomato_shared.redis_client import (
    KEY_BUDGET_INR_PREFIX,
    KEY_BUDGET_TOKENS_PREFIX,
    KEY_CB_PREFIX,
    KEY_LATENCY_PREFIX,
    get_redis,
)


def _period_window(period: str) -> tuple[datetime, datetime, str]:
    now = utcnow()
    p = (period or "yesterday").strip().lower()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    if p == "yesterday":
        return today_start - timedelta(days=1), today_start, "yesterday"
    if p == "today":
        return today_start, now, "today"
    if p in ("last_7d", "7d", "week", "last_week"):
        return now - timedelta(days=7), now, "last_7d"
    if p in ("last_30d", "30d", "month", "last_month"):
        return now - timedelta(days=30), now, "last_30d"
    return now - timedelta(hours=24), now, "last_24h"


async def query_top_spending_teams(
    period: str = "yesterday",
    limit: int = 5,
) -> dict[str, Any]:
    start_dt, end_dt, canonical_period = _period_window(period)
    async with get_session_factory()() as session:
        rows = (
            await session.execute(
                text(
                    """
                    SELECT
                        t.team_id,
                        COALESCE(tm.name, t.team_id) AS team_name,
                        COALESCE(tm.budget_inr, 0.0)::float AS budget_inr,
                        COUNT(*)::int AS requests,
                        COUNT(*) FILTER (WHERE t.status_code >= 400)::int AS errors,
                        COALESCE(SUM(t.total_tokens), 0)::bigint AS total_tokens,
                        COALESCE(SUM(t.cost_inr), 0.0)::float AS cost_inr
                    FROM traces t
                    LEFT JOIN teams tm ON tm.id = t.team_id
                    WHERE t.created_at >= :start_dt AND t.created_at < :end_dt
                    GROUP BY t.team_id, tm.name, tm.budget_inr
                    ORDER BY cost_inr DESC, requests DESC
                    LIMIT :limit
                    """
                ),
                {"start_dt": start_dt, "end_dt": end_dt, "limit": max(1, min(limit, 50))},
            )
        ).mappings().all()

    teams = [
        {
            "rank": idx + 1,
            "team_id": r["team_id"],
            "team_name": r["team_name"],
            "cost_inr": round(float(r["cost_inr"]), 6),
            "budget_inr": round(float(r["budget_inr"]), 2),
            "requests": int(r["requests"]),
            "errors": int(r["errors"]),
            "total_tokens": int(r["total_tokens"]),
        }
        for idx, r in enumerate(rows)
    ]

    if teams:
        top = teams[0]
        answer = (
            f"Team '{top['team_name']}' spent the most during {canonical_period}: "
            f"₹{top['cost_inr']:.6f} across {top['requests']} requests "
            f"({top['total_tokens']:,} tokens)."
        )
    else:
        answer = f"No LLM spend was recorded during {canonical_period}."

    return {
        "period": canonical_period,
        "window_start": start_dt.isoformat(),
        "window_end": end_dt.isoformat(),
        "answer": answer,
        "top_team": teams[0] if teams else None,
        "teams": teams,
    }


async def query_platform_observability(
    hours: int = 24,
    team_name: str | None = None,
) -> dict[str, Any]:
    since = utcnow() - timedelta(hours=max(1, min(hours, 720)))
    params: dict[str, Any] = {"since": since}
    team_filter = ""

    async with get_session_factory()() as session:
        if team_name:
            team = (
                await session.execute(select(Team).where(Team.name == team_name))
            ).scalar_one_or_none()
            if team is None:
                return {"error": f"Team '{team_name}' not found."}
            params["team_id"] = team.id
            team_filter = " AND t.team_id = :team_id"

        row = (
            await session.execute(
                text(
                    f"""
                    SELECT
                        COUNT(*)::int AS total_requests,
                        COUNT(*) FILTER (WHERE t.status_code >= 400)::int AS error_count,
                        COALESCE(SUM(t.cost_inr), 0.0)::float AS total_cost_inr,
                        COALESCE(SUM(t.total_tokens), 0)::bigint AS total_tokens,
                        COUNT(*) FILTER (WHERE t.cache_hit)::int AS cache_hits,
                        COUNT(*) FILTER (WHERE t.fallback_used)::int AS fallback_count,
                        COUNT(*) FILTER (WHERE jsonb_array_length(t.pii_redacted_types) > 0)::int
                            AS pii_redacted_count,
                        COUNT(*) FILTER (WHERE t.guardrail_blocked)::int AS guardrail_blocked_count,
                        COALESCE(
                            PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY t.latency_ms), 0.0
                        )::float AS p50_latency_ms,
                        COALESCE(
                            PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY t.latency_ms), 0.0
                        )::float AS p95_latency_ms,
                        COALESCE(
                            PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY t.gateway_overhead_ms), 0.0
                        )::float AS p95_gateway_overhead_ms
                    FROM traces t
                    WHERE t.created_at >= :since {team_filter}
                    """
                ),
                params,
            )
        ).mappings().one()

    total = int(row["total_requests"])
    errors = int(row["error_count"])
    hits = int(row["cache_hits"])
    fallbacks = int(row["fallback_count"])
    return {
        "window_hours": hours,
        "team_filter": team_name,
        "total_requests": total,
        "error_count": errors,
        "error_rate_pct": round((errors / total) * 100.0, 2) if total else 0.0,
        "p50_latency_ms": round(float(row["p50_latency_ms"]), 2),
        "p95_latency_ms": round(float(row["p95_latency_ms"]), 2),
        "p95_gateway_overhead_ms": round(float(row["p95_gateway_overhead_ms"]), 2),
        "total_cost_inr": round(float(row["total_cost_inr"]), 6),
        "total_tokens": int(row["total_tokens"]),
        "cache_hit_rate_pct": round((hits / total) * 100.0, 2) if total else 0.0,
        "fallback_rate_pct": round((fallbacks / total) * 100.0, 2) if total else 0.0,
        "pii_redacted_requests": int(row["pii_redacted_count"]),
        "guardrail_blocked_requests": int(row["guardrail_blocked_count"]),
    }


async def query_teams_and_budgets() -> dict[str, Any]:
    async with get_session_factory()() as session:
        teams = (
            await session.execute(select(Team).order_by(desc(Team.created_at)))
        ).scalars().all()

    redis = get_redis()
    items: list[dict[str, Any]] = []
    for t in teams:
        spent_inr = t.spent_inr
        tokens_used = t.tokens_used
        try:
            r_inr, r_tok = await redis.mget(
                f"{KEY_BUDGET_INR_PREFIX}{t.id}",
                f"{KEY_BUDGET_TOKENS_PREFIX}{t.id}",
            )
            if r_inr is not None:
                spent_inr = max(spent_inr, float(r_inr))
            if r_tok is not None:
                tokens_used = max(tokens_used, int(r_tok))
        except RedisError:
            pass
        items.append(
            {
                "team_id": t.id,
                "name": t.name,
                "routing_policy": t.routing_policy,
                "budget_inr": t.budget_inr,
                "spent_inr": round(spent_inr, 6),
                "remaining_inr": round(max(0.0, t.budget_inr - spent_inr), 6),
                "tokens_used": tokens_used,
                "blocked_topics": list(t.blocked_topics or []),
                "shadow_enabled": t.shadow_enabled,
            }
        )
    return {"team_count": len(items), "teams": items}


async def query_provider_health() -> dict[str, Any]:
    settings = get_settings()
    providers = settings.configured_providers()
    redis = get_redis()
    statuses: list[dict[str, Any]] = []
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
        statuses.append(
            {
                "provider": p,
                "circuit_state": state,
                "consecutive_failures": failures,
                "ewma_latency_ms": ewma_ms,
            }
        )
    return {"providers": statuses}


async def query_traces(
    trace_id: str | None = None,
    team_name: str | None = None,
    provider: str | None = None,
    errors_only: bool = False,
    limit: int = 15,
) -> dict[str, Any]:
    async with get_session_factory()() as session:
        stmt = (
            select(TraceRecord, Team.name)
            .outerjoin(Team, Team.id == TraceRecord.team_id)
            .order_by(desc(TraceRecord.created_at))
            .limit(max(1, min(limit, 100)))
        )
        if trace_id:
            stmt = stmt.where(TraceRecord.trace_id == trace_id)
        if team_name:
            stmt = stmt.where(Team.name == team_name)
        if provider:
            stmt = stmt.where(TraceRecord.provider == provider)
        if errors_only:
            stmt = stmt.where(TraceRecord.status_code >= 400)

        rows = (await session.execute(stmt)).all()

    return {
        "count": len(rows),
        "traces": [
            {
                "trace_id": t.trace_id,
                "created_at": t.created_at.isoformat(),
                "team": tname or t.team_id,
                "provider": t.provider,
                "model": t.resolved_model,
                "status_code": t.status_code,
                "latency_ms": round(float(t.latency_ms), 2),
                "cost_inr": round(float(t.cost_inr), 6),
                "total_tokens": t.total_tokens,
                "cache_hit": t.cache_hit,
                "fallback_used": t.fallback_used,
                "pii_redacted_types": list(t.pii_redacted_types or []),
                "ab_variant": t.ab_variant,
                "request_preview": t.request_preview,
                "error_type": t.error_type,
            }
            for t, tname in rows
        ],
    }


async def query_prompts() -> dict[str, Any]:
    async with get_session_factory()() as session:
        prompts = (
            await session.execute(
                select(Prompt).options(selectinload(Prompt.versions)).order_by(Prompt.name)
            )
        ).scalars().all()

    return {
        "count": len(prompts),
        "prompts": [
            {
                "name": p.name,
                "description": p.description,
                "live_version": p.live_version,
                "versions": [
                    {
                        "version": v.version,
                        "variables": list(v.variables or []),
                        "changelog": v.changelog,
                        "is_live": v.version == p.live_version,
                    }
                    for v in sorted(p.versions, key=lambda x: x.version)
                ],
            }
            for p in prompts
        ],
    }


async def execute_promote_prompt(prompt_name: str, version: int) -> dict[str, Any]:
    async with get_session_factory()() as session:
        prompt = (
            await session.execute(select(Prompt).where(Prompt.name == prompt_name))
        ).scalar_one_or_none()
        if prompt is None:
            return {"error": f"Prompt '{prompt_name}' not found."}
        pv = (
            await session.execute(
                select(PromptVersion).where(
                    PromptVersion.prompt_id == prompt.id,
                    PromptVersion.version == version,
                )
            )
        ).scalar_one_or_none()
        if pv is None:
            return {"error": f"Version {version} not found for prompt '{prompt_name}'."}

        prev = prompt.live_version
        prompt.live_version = pv.version
        await session.commit()
        await cache_live_prompt(
            get_redis(),
            ResolvedPrompt(
                prompt_id=prompt.id,
                name=prompt.name,
                version=pv.version,
                template=pv.template,
                variables=list(pv.variables or []),
                recommended_model=pv.recommended_model,
                is_live=True,
            ),
        )
    return {
        "status": "promoted",
        "prompt_name": prompt_name,
        "previous_live_version": prev,
        "live_version": version,
    }


async def query_ab_experiment_metrics(experiment_name: str | None = None) -> dict[str, Any]:
    async with get_session_factory()() as session:
        stmt = select(ABExperiment).order_by(desc(ABExperiment.created_at))
        if experiment_name:
            stmt = stmt.where(ABExperiment.name == experiment_name)
        exps = (await session.execute(stmt)).scalars().all()

        results: list[dict[str, Any]] = []
        for exp in exps:
            rows = (
                await session.execute(
                    text(
                        """
                        SELECT
                            ab_variant AS variant,
                            COUNT(*)::int AS requests,
                            COUNT(*) FILTER (WHERE status_code >= 400)::int AS errors,
                            COALESCE(
                                PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY latency_ms), 0.0
                            )::float AS p50_latency_ms,
                            COALESCE(
                                PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0.0
                            )::float AS p95_latency_ms,
                            COALESCE(AVG(cost_inr), 0.0)::float AS avg_cost_inr,
                            COALESCE(SUM(cost_inr), 0.0)::float AS total_cost_inr
                        FROM traces
                        WHERE ab_experiment_id = :exp_id
                        GROUP BY ab_variant
                        ORDER BY ab_variant ASC
                        """
                    ),
                    {"exp_id": exp.id},
                )
            ).mappings().all()

            results.append(
                {
                    "id": exp.id,
                    "name": exp.name,
                    "is_active": exp.is_active,
                    "traffic_split_b": exp.traffic_split_b,
                    "variant_a": f"{exp.variant_a_name} ({exp.variant_a_provider}/{exp.variant_a_model})",
                    "variant_b": f"{exp.variant_b_name} ({exp.variant_b_provider}/{exp.variant_b_model})",
                    "metrics": [
                        {
                            "variant": r["variant"],
                            "requests": int(r["requests"]),
                            "error_rate_pct": (
                                round((int(r["errors"]) / int(r["requests"])) * 100.0, 2)
                                if r["requests"]
                                else 0.0
                            ),
                            "p50_latency_ms": round(float(r["p50_latency_ms"]), 2),
                            "p95_latency_ms": round(float(r["p95_latency_ms"]), 2),
                            "avg_cost_inr": round(float(r["avg_cost_inr"]), 6),
                            "total_cost_inr": round(float(r["total_cost_inr"]), 6),
                        }
                        for r in rows
                    ],
                }
            )
    return {"experiment_count": len(results), "experiments": results}


async def query_eval_runs(limit: int = 5) -> dict[str, Any]:
    async with get_session_factory()() as session:
        runs = (
            await session.execute(
                select(EvalRun).order_by(desc(EvalRun.created_at)).limit(max(1, min(limit, 25)))
            )
        ).scalars().all()

    return {
        "count": len(runs),
        "runs": [
            {
                "id": r.id,
                "name": r.name,
                "prompt_name": r.prompt_name,
                "versions": r.versions,
                "status": r.status,
                "winner": (r.summary or {}).get("winner") if isinstance(r.summary, dict) else None,
                "variants": (r.summary or {}).get("variants", [])
                if isinstance(r.summary, dict)
                else [],
            }
            for r in runs
        ],
    }


async def query_ask_platform(question: str) -> dict[str, Any]:
    """Route a natural-language operator question to the best platform query."""
    q = (question or "").strip().lower()
    if any(k in q for k in ("spend", "spent", "cost", "expensive", "budget", "bill", "rupee")):
        if "yesterday" in q:
            return await query_top_spending_teams(period="yesterday")
        if "today" in q:
            return await query_top_spending_teams(period="today")
        if "week" in q or "7" in q:
            return await query_top_spending_teams(period="last_7d")
        return await query_top_spending_teams(period="last_24h")
    if any(k in q for k in ("provider", "circuit", "health", "down", "outage")):
        return await query_provider_health()
    if any(k in q for k in ("a/b", "ab ", "experiment", "variant", "split")):
        return await query_ab_experiment_metrics()
    if any(k in q for k in ("prompt", "version", "live")):
        return await query_prompts()
    if any(k in q for k in ("eval", "accuracy", "benchmark")):
        return await query_eval_runs()
    if any(k in q for k in ("error", "fail", "trace")):
        return await query_traces(errors_only=("error" in q or "fail" in q))
    return await query_platform_observability(hours=24)
