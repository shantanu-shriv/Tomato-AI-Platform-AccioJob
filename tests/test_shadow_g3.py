import time
import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete
from tomato_control_plane.main import app as control_plane_app
from tomato_eval_worker.shadow import GatewayShadowInvoker, ShadowConsumer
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
from tomato_gateway.resilience import get_circuit_breaker, reset_circuit_breaker
from tomato_gateway.shadow import flush_shadow_publish_tasks
from tomato_gateway.tracing import flush_trace_publish_tasks
from tomato_shared import close_db, close_redis, init_db
from tomato_shared.config import Settings
from tomato_shared.database import get_session_factory
from tomato_shared.models import ShadowComparison, Team


class FixedReplyAdapter(BaseProviderAdapter):
    def __init__(self, name: str, reply: str, latency_ms: float) -> None:
        super().__init__(client=get_http_client(), timeout_seconds=5.0)
        self.name = name
        self.reply = reply
        self.latency_ms = latency_ms

    async def chat_completion(self, model: str, payload: dict) -> ProviderCompletionResult:
        resp = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": self.reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        }
        return ProviderCompletionResult(
            provider=self.name,
            model=model,
            response_json=resp,
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            provider_latency_ms=self.latency_ms,
            response_text=self.reply,
        )

    async def chat_completion_stream(self, model: str, payload: dict) -> ProviderStreamSession:
        raise NotImplementedError


@pytest.fixture(autouse=True)
async def setup_shadow():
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
    registry.register(
        "groq",
        FixedReplyAdapter(
            "groq",
            "Your Tomato biryani order is eligible for a full refund of ₹500.",
            latency_ms=15.0,
        ),
    )
    registry.register(
        "gemini",
        FixedReplyAdapter(
            "gemini",
            "Your biryani order qualifies for a ₹500 full refund from Tomato.",
            latency_ms=42.0,
        ),
    )
    cb = reset_circuit_breaker()
    await cb.reset()
    yield
    await flush_shadow_publish_tasks()
    await flush_trace_publish_tasks()
    await flush_cache_background_tasks()
    await flush_usage_background_tasks()
    await get_circuit_breaker().reset()
    await close_http_client()
    await close_redis()
    await close_db()


async def test_shadow_traffic_async_pipeline_and_comparison_report():
    gw_transport = ASGITransport(app=gateway_app)
    cp_transport = ASGITransport(app=control_plane_app)

    async with (
        AsyncClient(transport=gw_transport, base_url="http://gw") as gw,
        AsyncClient(transport=cp_transport, base_url="http://cp") as cp,
    ):
        t_resp = await cp.post(
            "/api/teams",
            json={
                "name": f"shadow-team-{uuid.uuid4().hex[:8]}",
                "routing_policy": "cheapest",  # routes primary to groq llama-3.1-8b-instant
                "shadow_enabled": True,
                "shadow_sample_rate": 1.0,
                "shadow_provider": "gemini",
                "shadow_model": "gemini-3.5-flash-lite",
                "cache_enabled": False,
            },
        )
        assert t_resp.status_code == 201
        team_id = t_resp.json()["id"]
        api_key = t_resp.json()["initial_api_key"]

        consumer = ShadowConsumer(
            consumer_name=f"test-shadow-{uuid.uuid4().hex[:6]}",
            invoker=GatewayShadowInvoker(api_key=api_key, http_client=gw),
        )
        await consumer.ensure_group()
        await consumer.consume_once(batch_size=50, block_ms=50)

        try:
            # Fire 2 primary requests -> both sampled 100% into shadow queue
            for i in range(2):
                r = await gw.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": "auto",
                        "messages": [{"role": "user", "content": f"Check refund #{i}"}],
                    },
                )
                assert r.status_code == 200
                assert r.headers["x-tomato-provider"] == "groq"
                assert r.headers["x-tomato-shadow-sampled"] == "true"

            await flush_shadow_publish_tasks()
            processed = await consumer.consume_once(batch_size=10, block_ms=300)
            assert processed >= 2

            # Verify Control Plane Shadow Comparison Report
            rep_resp = await cp.get(f"/api/shadow/report?team_id={team_id}")
            assert rep_resp.status_code == 200
            report = rep_resp.json()
            assert report["total_comparisons"] == 2
            assert len(report["pairs"]) == 1
            pair = report["pairs"][0]
            assert pair["primary_provider"] == "groq"
            assert pair["shadow_provider"] == "gemini"
            assert pair["shadow_model"] == "gemini-3.5-flash-lite"
            assert pair["primary_success_rate"] == 1.0
            assert pair["shadow_success_rate"] == 1.0
            assert pair["avg_semantic_similarity"] >= 0.85
            assert pair["high_agreement_rate"] == 1.0
            assert len(report["recent"]) == 2
        finally:
            await flush_shadow_publish_tasks()
            await flush_trace_publish_tasks()
            await clear_team_cache(team_id)
            async with get_session_factory()() as session:
                await session.execute(
                    delete(ShadowComparison).where(ShadowComparison.team_id == team_id)
                )
                team = await session.get(Team, team_id)
                if team:
                    await session.delete(team)
                await session.commit()
