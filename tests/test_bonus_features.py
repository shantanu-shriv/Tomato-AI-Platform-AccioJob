import json
import time
import uuid
from datetime import timedelta

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete
from tomato_control_plane.main import app as control_plane_app
from tomato_gateway.cache import clear_team_cache, flush_cache_background_tasks
from tomato_gateway.limits import flush_usage_background_tasks
from tomato_gateway.main import app as gateway_app
from tomato_gateway.providers import (
    BaseProviderAdapter,
    ProviderCompletionResult,
    ProviderStreamSession,
    close_http_client,
    get_http_client,
    reset_provider_registry,
)
from tomato_gateway.resilience import clear_ab_l1_cache, get_circuit_breaker, reset_circuit_breaker
from tomato_gateway.tracing import flush_trace_publish_tasks
from tomato_mcp_server.server import mcp
from tomato_shared import close_db, close_redis, init_db, redact_pii_text
from tomato_shared.config import Settings
from tomato_shared.database import get_session_factory
from tomato_shared.models import ABExperiment, Team, TraceRecord, utcnow
from tomato_trace_worker.consumer import TraceConsumer


class FastStubAdapter(BaseProviderAdapter):
    def __init__(self, name: str, latency_ms: float) -> None:
        super().__init__(client=get_http_client(), timeout_seconds=5.0)
        self.name = name
        self.latency_ms = latency_ms
        self.captured: list[dict] = []

    async def chat_completion(self, model: str, payload: dict) -> ProviderCompletionResult:
        self.captured.append(payload)
        reply = f"Reply from {self.name}/{model}"
        resp = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 30, "completion_tokens": 15, "total_tokens": 45},
        }
        return ProviderCompletionResult(
            provider=self.name,
            model=model,
            response_json=resp,
            prompt_tokens=30,
            completion_tokens=15,
            total_tokens=45,
            provider_latency_ms=self.latency_ms,
            response_text=reply,
        )

    async def chat_completion_stream(self, model: str, payload: dict) -> ProviderStreamSession:
        raise NotImplementedError


@pytest.fixture(autouse=True)
async def setup_bonus():
    await init_db()
    clear_ab_l1_cache()
    settings = Settings(
        GROQ_API_KEY="dummy_groq",
        GEMINI_API_KEY="dummy_gemini",
        OPENAI_API_KEY="",
        ANTHROPIC_API_KEY="",
        OPENROUTER_API_KEY="",
        ENABLE_MOCK_PROVIDER=False,
    )
    registry = reset_provider_registry(settings=settings)
    registry.register("groq", FastStubAdapter("groq", latency_ms=14.0))
    registry.register("gemini", FastStubAdapter("gemini", latency_ms=38.0))
    cb = reset_circuit_breaker()
    await cb.reset()
    yield
    clear_ab_l1_cache()
    await flush_trace_publish_tasks()
    await flush_cache_background_tasks()
    await flush_usage_background_tasks()
    await get_circuit_breaker().reset()
    await close_http_client()
    await close_redis()
    await close_db()


def test_hindi_devanagari_and_hinglish_pii_redaction():
    hindi_msg = (
        "नमस्ते, मेरा ऑर्डर ORD-1001 (₹450) देर से आया। "
        "मेरा मोबाइल +९१ ९८७६५४३२१०, आधार २३४५ ६७८९ ०१२३, "
        "पैन नंबर: abcde1234f और ईमेल aarav@tomato.in है।"
    )
    redacted, types = redact_pii_text(hindi_msg)
    assert types == ["aadhaar", "email", "pan", "phone"]
    assert "९८७६५४३२१०" not in redacted
    assert "२३४५ ६७८९ ०१२३" not in redacted
    assert "abcde1234f" not in redacted
    assert "aarav@tomato.in" not in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_AADHAAR]" in redacted
    assert "[REDACTED_PAN]" in redacted
    assert "[REDACTED_EMAIL]" in redacted
    # Devanagari prose, order ID, and rupee amount remain intact
    assert "नमस्ते, मेरा ऑर्डर ORD-1001 (₹450) देर से आया।" in redacted

    # Devanagari-digit PAN + Hindi-labelled phone with spaces
    mixed_msg = "कृपया फ़ोन नंबर: 98765 43210 पर कॉल करें, पैन ABCDE१२३४F और आधार १२३४५६७८९०१२।"
    redacted2, types2 = redact_pii_text(mixed_msg)
    assert types2 == ["aadhaar", "pan", "phone"]
    assert "98765 43210" not in redacted2
    assert "ABCDE१२३४F" not in redacted2
    assert "१२३४५६७८९०१२" not in redacted2
    assert "कृपया" in redacted2


async def test_hindi_pii_redacted_before_provider_in_gateway():
    groq_spy = FastStubAdapter("groq", latency_ms=10.0)
    settings = Settings(
        GROQ_API_KEY="dummy_groq",
        GEMINI_API_KEY="dummy_gemini",
        OPENAI_API_KEY="",
        ANTHROPIC_API_KEY="",
        OPENROUTER_API_KEY="",
        ENABLE_MOCK_PROVIDER=False,
    )
    registry = reset_provider_registry(settings=settings)
    registry.register("groq", groq_spy)

    transport = ASGITransport(app=gateway_app)
    async with AsyncClient(transport=transport, base_url="http://gw") as gw:
        t_resp = await gw.post("/api/eval/team", json={})
        api_key = t_resp.json()["api_key"]
        team_id = t_resp.json()["team_id"]
        try:
            r = await gw.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Provider": "groq"},
                json={
                    "model": "auto",
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "मेरा फ़ोन +९१ ९८७६५४३२१०, आधार १२३४-५६७८-९०१२, "
                                "पैन ZYXWV९८७६K और ईमेल hindi@tomato.in है।"
                            ),
                        }
                    ],
                },
            )
            assert r.status_code == 200
            assert r.headers["x-tomato-pii-redacted"] == "aadhaar,email,pan,phone"
            sent = groq_spy.captured[0]["messages"][0]["content"]
            assert "९८७६५४३२१०" not in sent
            assert "१२३४-५६७८-९०१२" not in sent
            assert "ZYXWV९८७६K" not in sent
            assert "hindi@tomato.in" not in sent
        finally:
            await flush_trace_publish_tasks()
            await clear_team_cache(team_id)
            async with get_session_factory()() as session:
                team = await session.get(Team, team_id)
                if team:
                    await session.delete(team)
                    await session.commit()


async def test_ab_routing_sticky_bucketing_and_online_metrics():
    gw_transport = ASGITransport(app=gateway_app)
    cp_transport = ASGITransport(app=control_plane_app)

    consumer = TraceConsumer(consumer_name=f"ab-worker-{uuid.uuid4().hex[:6]}")
    await consumer.ensure_group()
    await consumer.drain()

    exp_id: str | None = None
    team_id: str | None = None

    async with (
        AsyncClient(transport=gw_transport, base_url="http://gw") as gw,
        AsyncClient(transport=cp_transport, base_url="http://cp") as cp,
    ):
        try:
            t_resp = await cp.post(
                "/api/teams",
                json={
                    "name": f"ab-team-{uuid.uuid4().hex[:8]}",
                    "cache_enabled": False,
                    "default_key_rpm": 500,
                },
            )
            assert t_resp.status_code == 201
            team_id = t_resp.json()["id"]
            api_key = t_resp.json()["initial_api_key"]

            # Create 50/50 A/B experiment on this team
            exp_resp = await cp.post(
                "/api/ab/experiments",
                json={
                    "name": f"ab-exp-{uuid.uuid4().hex[:8]}",
                    "team_id": team_id,
                    "variant_a_name": "control",
                    "variant_a_provider": "groq",
                    "variant_a_model": "llama-3.1-8b-instant",
                    "variant_b_name": "treatment",
                    "variant_b_provider": "gemini",
                    "variant_b_model": "gemini-3.5-flash-lite",
                    "traffic_split_b": 0.5,
                    "sticky_by_user": True,
                },
            )
            assert exp_resp.status_code == 201
            exp_id = exp_resp.json()["id"]
            exp_name = exp_resp.json()["name"]
            clear_ab_l1_cache()

            # 1. Verify sticky bucketing for the same user
            sticky_variants = set()
            for i in range(4):
                r = await gw.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": "auto",
                        "user": "user_sticky_99",
                        "messages": [{"role": "user", "content": f"Sticky check {i}"}],
                    },
                )
                assert r.status_code == 200
                assert r.headers["x-tomato-ab-experiment"] == exp_name
                sticky_variants.add(r.headers["x-tomato-ab-variant"])
            assert len(sticky_variants) == 1

            # 2. Send 20 requests across 20 distinct users -> both variants must get traffic
            seen_variants: dict[str, int] = {"control": 0, "treatment": 0}
            for i in range(20):
                r = await gw.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": "auto",
                        "user": f"customer_{i}",
                        "messages": [{"role": "user", "content": f"Order query {i}"}],
                    },
                )
                assert r.status_code == 200
                v = r.headers["x-tomato-ab-variant"]
                seen_variants[v] = seen_variants.get(v, 0) + 1
                expected_prov = "groq" if v == "control" else "gemini"
                assert r.headers["x-tomato-provider"] == expected_prov

            assert seen_variants["control"] > 0
            assert seen_variants["treatment"] > 0

            # 3. Drain traces and verify live online metrics API
            await flush_trace_publish_tasks()
            await consumer.drain()

            m_resp = await cp.get(f"/api/ab/experiments/{exp_id}/metrics")
            assert m_resp.status_code == 200
            metrics = m_resp.json()
            assert metrics["total_requests"] == 24
            assert len(metrics["variants"]) == 2
            assert metrics["recommendation"]
            for v_stat in metrics["variants"]:
                assert v_stat["requests"] > 0
                assert v_stat["success_rate"] == 1.0
                assert v_stat["avg_cost_inr"] > 0.0
                assert v_stat["p95_latency_ms"] >= v_stat["p50_latency_ms"]
        finally:
            await flush_trace_publish_tasks()
            if exp_id:
                await cp.delete(f"/api/ab/experiments/{exp_id}")
            if team_id:
                async with get_session_factory()() as session:
                    await session.execute(
                        delete(TraceRecord).where(TraceRecord.team_id == team_id)
                    )
                    team = await session.get(Team, team_id)
                    if team:
                        await session.delete(team)
                    await session.commit()


async def test_mcp_server_tools_and_yesterday_top_spender():
    # Verify official FastMCP server registers all platform tools
    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    assert {
        "get_top_spending_teams",
        "get_platform_observability",
        "list_teams_and_budgets",
        "get_provider_health",
        "search_traces",
        "list_prompts",
        "promote_prompt",
        "get_ab_experiment_metrics",
        "get_eval_runs",
        "ask_platform",
    }.issubset(tool_names)

    # Seed two teams with traces stamped strictly inside YESTERDAY (UTC)
    now = utcnow()
    yesterday_noon = now.replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=1)

    t_big = Team(name=f"mcp-big-spender-{uuid.uuid4().hex[:6]}", budget_inr=5000.0)
    t_small = Team(name=f"mcp-small-spender-{uuid.uuid4().hex[:6]}", budget_inr=500.0)

    async with get_session_factory()() as session:
        session.add_all([t_big, t_small])
        await session.flush()
        big_id, small_id = t_big.id, t_small.id

        session.add_all(
            [
                TraceRecord(
                    trace_id=f"tr_y1_{uuid.uuid4().hex[:8]}",
                    request_id=f"req_y1_{uuid.uuid4().hex[:8]}",
                    created_at=yesterday_noon,
                    team_id=big_id,
                    provider="gemini",
                    resolved_model="gemini-3.5-flash",
                    prompt_tokens=2000,
                    completion_tokens=1000,
                    total_tokens=3000,
                    cost_inr=999.50,
                    latency_ms=210.0,
                    status_code=200,
                ),
                TraceRecord(
                    trace_id=f"tr_y2_{uuid.uuid4().hex[:8]}",
                    request_id=f"req_y2_{uuid.uuid4().hex[:8]}",
                    created_at=yesterday_noon,
                    team_id=small_id,
                    provider="groq",
                    resolved_model="llama-3.1-8b-instant",
                    prompt_tokens=200,
                    completion_tokens=100,
                    total_tokens=300,
                    cost_inr=2.25,
                    latency_ms=80.0,
                    status_code=200,
                ),
            ]
        )
        await session.commit()

    try:
        # 1. Call MCP tool `get_top_spending_teams(period="yesterday")`
        top_res = await mcp.call_tool(
            "get_top_spending_teams", {"period": "yesterday", "limit": 5}
        )
        data = json.loads(top_res.content[0].text)
        assert data["period"] == "yesterday"
        assert data["top_team"]["team_name"] == t_big.name
        assert data["top_team"]["cost_inr"] == pytest.approx(999.50, rel=1e-4)
        assert t_big.name in data["answer"]

        # 2. Call MCP natural-language tool `ask_platform("which team spent the most yesterday?")`
        ask_res = await mcp.call_tool(
            "ask_platform", {"question": "which team spent the most yesterday?"}
        )
        ask_data = json.loads(ask_res.content[0].text)
        assert ask_data["top_team"]["team_name"] == t_big.name
        assert "999.50" in ask_data["answer"]

        # 3. Call MCP tool `get_provider_health`
        health_res = await mcp.call_tool("get_provider_health", {})
        health_data = json.loads(health_res.content[0].text)
        assert "providers" in health_data
    finally:
        async with get_session_factory()() as session:
            await session.execute(
                delete(TraceRecord).where(TraceRecord.team_id.in_([big_id, small_id]))
            )
            await session.execute(delete(ABExperiment).where(ABExperiment.team_id == big_id))
            for tid in (big_id, small_id):
                obj = await session.get(Team, tid)
                if obj:
                    await session.delete(obj)
            await session.commit()
