import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete
from tomato_control_plane.main import app as control_plane_app
from tomato_gateway.cache import clear_team_cache, flush_cache_background_tasks
from tomato_gateway.limits import flush_usage_background_tasks
from tomato_gateway.main import app as gateway_app
from tomato_gateway.providers import (
    MockProviderAdapter,
    close_http_client,
    get_http_client,
    reset_provider_registry,
)
from tomato_gateway.resilience import get_circuit_breaker, reset_circuit_breaker
from tomato_gateway.tracing import flush_trace_publish_tasks
from tomato_shared import close_db, close_redis, init_db
from tomato_shared.config import Settings
from tomato_shared.database import get_session_factory
from tomato_shared.models import Team, TraceRecord
from tomato_trace_worker.consumer import TraceConsumer


@pytest.fixture(autouse=True)
async def setup_observability():
    await init_db()
    settings = Settings(
        GROQ_API_KEY="dummy_groq",
        GEMINI_API_KEY="dummy_gemini",
        OPENAI_API_KEY="",
        ANTHROPIC_API_KEY="",
        OPENROUTER_API_KEY="",
        ENABLE_MOCK_PROVIDER=False,
    )
    registry = reset_provider_registry(settings=settings)
    registry.register("groq", MockProviderAdapter(client=get_http_client(), name="groq"))
    registry.register("gemini", MockProviderAdapter(client=get_http_client(), name="gemini"))
    cb = reset_circuit_breaker()
    await cb.reset()
    yield
    await flush_trace_publish_tasks()
    await flush_cache_background_tasks()
    await flush_usage_background_tasks()
    await get_circuit_breaker().reset()
    await close_http_client()
    await close_redis()
    await close_db()


async def _cleanup(team_id: str) -> None:
    await flush_trace_publish_tasks()
    await flush_cache_background_tasks()
    await flush_usage_background_tasks()
    await clear_team_cache(team_id)
    async with get_session_factory()() as session:
        await session.execute(delete(TraceRecord).where(TraceRecord.team_id == team_id))
        team = await session.get(Team, team_id)
        if team is not None:
            await session.delete(team)
        await session.commit()


async def test_async_trace_pipeline_pii_safety_and_observability_dashboard():
    gw_transport = ASGITransport(app=gateway_app)
    cp_transport = ASGITransport(app=control_plane_app)
    consumer = TraceConsumer(consumer_name=f"test-worker-{uuid.uuid4().hex[:6]}")
    await consumer.ensure_group()
    # Drain any leftover events from earlier tests before starting
    await consumer.drain()

    async with (
        AsyncClient(transport=gw_transport, base_url="http://gw") as gw,
        AsyncClient(transport=cp_transport, base_url="http://cp") as cp,
    ):
        t_resp = await cp.post(
            "/api/teams",
            json={
                "name": f"obs-team-{uuid.uuid4().hex[:8]}",
                "routing_policy": "cheapest",
                "budget_inr": 500.0,
                "blocked_topics": ["crypto"],
                "cache_enabled": True,
                "cache_similarity_threshold": 0.90,
            },
        )
        assert t_resp.status_code == 201
        team_id = t_resp.json()["id"]
        api_key = t_resp.json()["initial_api_key"]
        shared_trace_id = f"tr_agent_{uuid.uuid4().hex[:10]}"

        try:
            # 1. Request with PII -> 200 OK (cache MISS)
            r1 = await gw.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": "auto",
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "Where is order ORD-555? Contact 9876543210, ravi@tomato.in, "
                                "Aadhaar 1234 5678 9012, PAN ABCDE1234F."
                            ),
                        }
                    ],
                },
            )
            assert r1.status_code == 200
            assert r1.headers["x-tomato-trace-id"].startswith("tr_")
            await flush_cache_background_tasks()

            # 2. Exact repeat -> Cache HIT
            r2 = await gw.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": "auto",
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "Where is order ORD-555? Contact 9876543210, ravi@tomato.in, "
                                "Aadhaar 1234 5678 9012, PAN ABCDE1234F."
                            ),
                        }
                    ],
                },
            )
            assert r2.status_code == 200
            assert r2.headers["x-tomato-cache"] == "HIT"

            # 3. Streaming request with correlated trace_id (hop 1)
            async with gw.stream(
                "POST",
                "/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "X-Tomato-Trace-Id": shared_trace_id,
                    "X-Tomato-Cache-Bypass": "true",
                },
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Stream step 1"}],
                    "stream": True,
                },
            ) as sresp:
                assert sresp.status_code == 200
                _ = [line async for line in sresp.aiter_lines()]

            # 4. Chaos failover (groq -> gemini)
            r4 = await gw.post(
                "/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "X-Tomato-Chaos": "fail-provider=groq",
                },
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Fallback chaos check"}],
                },
            )
            assert r4.status_code == 200
            assert r4.headers["x-tomato-fallback-used"] == "true"

            # 5. Blocked topic -> 400 error trace
            r5 = await gw.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Buy bitcoin right now"}],
                },
            )
            assert r5.status_code == 400

            # 6. Correlated trace_id hop 2
            r6 = await gw.post(
                "/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "X-Tomato-Trace-Id": shared_trace_id,
                    "X-Tomato-Cache-Bypass": "true",
                },
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Non-stream step 2"}],
                },
            )
            assert r6.status_code == 200

            await flush_trace_publish_tasks()

            # Verify Gateway NEVER wrote synchronously to Postgres before trace-worker ran
            pre_traces = (await cp.get(f"/api/traces?team_id={team_id}")).json()
            assert pre_traces["total"] == 0

            # Now run dedicated trace-worker consumer to drain Redis Stream -> Postgres
            written = await consumer.drain()
            assert written >= 6

            # Query Control Plane Traces Explorer
            traces_resp = await cp.get(f"/api/traces?team_id={team_id}&limit=50")
            assert traces_resp.status_code == 200
            traces_data = traces_resp.json()
            assert traces_data["total"] == 6

            # Zero raw PII anywhere in stored traces!
            for item in traces_data["items"]:
                blob = f"{item['request_preview']} {item['response_preview']} {item['error_message']}"
                assert "9876543210" not in blob
                assert "ravi@tomato.in" not in blob
                assert "1234 5678 9012" not in blob
                assert "ABCDE1234F" not in blob

            # Verify multi-hop trace lookup
            multi_resp = await cp.get(f"/api/traces/{shared_trace_id}")
            assert multi_resp.status_code == 200
            assert multi_resp.json()["span_count"] == 2

            # Verify Observability Summary Dashboard metrics (p50/p95, error rate, spend by team)
            summary_resp = await cp.get(f"/api/observability/summary?hours=24&team_id={team_id}")
            assert summary_resp.status_code == 200
            summary = summary_resp.json()
            assert summary["total_requests"] == 6
            assert summary["error_count"] == 1
            assert summary["error_rate"] == pytest.approx(1 / 6, rel=1e-2)
            assert summary["cache_hits"] == 1
            assert summary["fallback_count"] == 1
            assert summary["guardrail_blocked_count"] == 1
            assert summary["pii_redacted_count"] >= 1
            assert summary["p50_latency_ms"] >= 0.0
            assert summary["p95_latency_ms"] >= summary["p50_latency_ms"]
            assert summary["total_cost_inr"] > 0.0
            assert len(summary["spend_by_team"]) == 1
            assert summary["spend_by_team"][0]["team_id"] == team_id
            assert summary["spend_by_team"][0]["requests"] == 6
            assert len(summary["by_provider"]) >= 3
            assert len(summary["timeseries"]) >= 1
        finally:
            await _cleanup(team_id)
