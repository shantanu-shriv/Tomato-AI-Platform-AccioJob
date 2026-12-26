import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient
from tomato_control_plane.main import app as control_plane_app
from tomato_gateway.limits import flush_usage_background_tasks
from tomato_gateway.main import app as gateway_app
from tomato_gateway.providers import (
    BaseProviderAdapter,
    MockProviderAdapter,
    ProviderCompletionResult,
    ProviderStreamSession,
    close_http_client,
    get_http_client,
    get_provider_registry,
    reset_provider_registry,
)
from tomato_gateway.resilience import get_circuit_breaker, reset_circuit_breaker
from tomato_shared import (
    calculate_cost_inr,
    close_db,
    close_redis,
    get_redis,
    get_settings,
    init_db,
)
from tomato_shared.database import get_session_factory
from tomato_shared.models import Team
from tomato_shared.redis_client import KEY_BUDGET_INR_PREFIX, KEY_BUDGET_TOKENS_PREFIX


class ExactTokenStubAdapter(BaseProviderAdapter):
    """Returns exact known token counts to assert 1:1 accounting parity."""

    def __init__(self, name: str = "mock", prompt_tokens: int = 137, completion_tokens: int = 42):
        super().__init__(client=get_http_client(), timeout_seconds=5.0)
        self.name = name
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens

    async def chat_completion(self, model: str, payload: dict) -> ProviderCompletionResult:
        resp = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Exact token reply"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
            },
        }
        return ProviderCompletionResult(
            provider=self.name,
            model=model,
            response_json=resp,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
            provider_latency_ms=2.5,
            response_text="Exact token reply",
        )

    async def chat_completion_stream(self, model: str, payload: dict) -> ProviderStreamSession:
        cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        session = ProviderStreamSession(
            provider=self.name,
            model=model,
            chunks=_empty_iter(),
        )

        async def _gen() -> AsyncIterator[str]:
            yield (
                "data: "
                + json.dumps(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {"index": 0, "delta": {"content": "Exact stream"}, "finish_reason": None}
                        ],
                    }
                )
                + "\n\n"
            )
            session.prompt_tokens = self.prompt_tokens
            session.completion_tokens = self.completion_tokens
            session.total_tokens = self.total_tokens
            yield (
                "data: "
                + json.dumps(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": self.prompt_tokens,
                            "completion_tokens": self.completion_tokens,
                            "total_tokens": self.total_tokens,
                        },
                    }
                )
                + "\n\n"
            )
            yield "data: [DONE]\n\n"
            session.completed = True

        session.chunks = _gen()
        return session


async def _empty_iter() -> AsyncIterator[str]:
    if False:  # pragma: no cover
        yield ""


@pytest.fixture(autouse=True)
async def setup_limits():
    await init_db()
    reset_provider_registry()
    cb = reset_circuit_breaker()
    await cb.reset()
    yield
    await flush_usage_background_tasks()
    await get_circuit_breaker().reset()
    await close_http_client()
    await close_redis()
    await close_db()


async def _cleanup_team(team_id: str) -> None:
    await flush_usage_background_tasks()
    redis = get_redis()
    await redis.delete(
        f"{KEY_BUDGET_INR_PREFIX}{team_id}",
        f"{KEY_BUDGET_TOKENS_PREFIX}{team_id}",
    )
    async with get_session_factory()() as session:
        team = await session.get(Team, team_id)
        if team is not None:
            await session.delete(team)
            await session.commit()


async def test_concurrent_rpm_rate_limit_exact_429():
    registry = get_provider_registry()
    registry.register("mock", MockProviderAdapter(client=get_http_client(), name="mock"))

    transport = ASGITransport(app=gateway_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        team_resp = await client.post("/api/eval/team", json={"rpm": 5, "budget_inr": 100.0})
        api_key = team_resp.json()["api_key"]
        team_id = team_resp.json()["team_id"]
        try:
            async def _call(i: int):
                return await client.post(
                    "/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "X-Tomato-Provider": "mock",
                    },
                    json={"model": "auto", "messages": [{"role": "user", "content": f"ping {i}"}]},
                )

            # Fire 12 concurrent requests against rpm=5 -> Lua script must allow EXACTLY 5
            responses = await asyncio.gather(*[_call(i) for i in range(12)])
            ok_resps = [r for r in responses if r.status_code == 200]
            limited_resps = [r for r in responses if r.status_code == 429]

            assert len(ok_resps) == 5, f"Expected exactly 5 OK, got {len(ok_resps)}"
            assert len(limited_resps) == 7, f"Expected exactly 7 429s, got {len(limited_resps)}"

            sample_429 = limited_resps[0]
            err = sample_429.json()["error"]
            assert err["type"] == "rate_limit_error"
            assert err["code"] == "rate_limit_exceeded"
            assert int(sample_429.headers["retry-after"]) >= 1
            assert sample_429.headers["x-ratelimit-limit"] == "5"
            assert sample_429.headers["x-ratelimit-remaining"] == "0"
        finally:
            await _cleanup_team(team_id)


async def test_inr_budget_zero_and_micro_exhaustion():
    registry = get_provider_registry()
    registry.register("mock", ExactTokenStubAdapter("mock", prompt_tokens=500, completion_tokens=500))

    transport = ASGITransport(app=gateway_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Case A: budget_inr = 0.0 -> blocked immediately on first request
        r_zero = await client.post("/api/eval/team", json={"rpm": 60, "budget_inr": 0.0})
        zero_key, zero_team = r_zero.json()["api_key"], r_zero.json()["team_id"]
        try:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {zero_key}", "X-Tomato-Provider": "mock"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 429
            assert resp.json()["error"]["code"] == "budget_exceeded"
        finally:
            await _cleanup_team(zero_team)

        # Case B: micro budget -> 1st request passes, deducts real INR cost, 2nd returns 429
        r_micro = await client.post("/api/eval/team", json={"rpm": 60, "budget_inr": 0.0001})
        micro_key, micro_team = r_micro.json()["api_key"], r_micro.json()["team_id"]
        try:
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {micro_key}", "X-Tomato-Provider": "mock"},
                json={"model": "auto", "messages": [{"role": "user", "content": "first"}]},
            )
            assert r1.status_code == 200
            assert float(r1.headers["x-tomato-cost-inr"]) > 0.0001

            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {micro_key}", "X-Tomato-Provider": "mock"},
                json={"model": "auto", "messages": [{"role": "user", "content": "second"}]},
            )
            assert r2.status_code == 429
            assert r2.json()["error"]["code"] == "budget_exceeded"
            assert r2.headers["x-budget-remaining-inr"] == "0.000000"
        finally:
            await _cleanup_team(micro_team)


async def test_token_budget_and_exact_usage_parity_streaming_and_sync():
    registry = get_provider_registry()
    stub = ExactTokenStubAdapter("mock", prompt_tokens=137, completion_tokens=42)
    registry.register("mock", stub)
    settings = get_settings()

    gw_transport = ASGITransport(app=gateway_app)
    cp_transport = ASGITransport(app=control_plane_app)
    async with (
        AsyncClient(transport=gw_transport, base_url="http://gw") as gw,
        AsyncClient(transport=cp_transport, base_url="http://cp") as cp,
    ):
        # Create team via Control Plane with exact token_budget = 350 (allows 2 calls of 179? No:
        # 1st -> 179 < 350 (allowed), 2nd -> 179 < 350 (allowed, brings total to 358 >= 350), 3rd -> 429!
        team_name = f"tok-budget-{uuid.uuid4().hex[:8]}"
        t_resp = await cp.post(
            "/api/teams",
            json={
                "name": team_name,
                "budget_inr": 100.0,
                "token_budget": 350,
                "default_key_rpm": 60,
            },
        )
        assert t_resp.status_code == 201
        team_id = t_resp.json()["id"]
        api_key = t_resp.json()["initial_api_key"]

        try:
            # Call 1: Non-streaming (137 + 42 = 179 tokens)
            r1 = await gw.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Provider": "mock"},
                json={"model": "auto", "messages": [{"role": "user", "content": "call 1"}]},
            )
            assert r1.status_code == 200
            assert r1.headers["x-tomato-prompt-tokens"] == "137"
            assert r1.headers["x-tomato-completion-tokens"] == "42"
            assert r1.headers["x-tomato-total-tokens"] == "179"

            # Call 2: Streaming SSE (137 + 42 = 179 tokens -> total now 358 >= 350)
            async with gw.stream(
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Provider": "mock"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "call 2"}],
                    "stream": True,
                },
            ) as sresp:
                assert sresp.status_code == 200
                _ = [line async for line in sresp.aiter_lines()]

            # Call 3: Must be rejected with 429 token_budget_exceeded!
            r3 = await gw.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Provider": "mock"},
                json={"model": "auto", "messages": [{"role": "user", "content": "call 3"}]},
            )
            assert r3.status_code == 429
            assert r3.json()["error"]["code"] == "token_budget_exceeded"

            # Flush background DB tasks & verify exact parity across Redis, Control Plane API, and Postgres
            await flush_usage_background_tasks()
            expected_single_cost = calculate_cost_inr(
                "mock", "mock-fast", 137, 42, usd_to_inr=settings.usd_to_inr_rate
            )
            expected_total_cost = round(expected_single_cost * 2, 6)

            usage_resp = await cp.get(f"/api/teams/{team_id}/usage")
            assert usage_resp.status_code == 200
            usage = usage_resp.json()
            assert usage["tokens_used"] == 358
            assert usage["spent_inr"] == pytest.approx(expected_total_cost, rel=1e-5)

            async with get_session_factory()() as session:
                db_team = await session.get(Team, team_id)
                assert db_team is not None
                assert db_team.tokens_used == 358
                assert db_team.spent_inr == pytest.approx(expected_total_cost, rel=1e-5)
        finally:
            await _cleanup_team(team_id)


async def test_usage_postgres_writes_coalesced_into_single_batch():
    """Verify multiple rapid requests coalesce into 1 batched Postgres UPDATE while Redis is immediate."""
    from tomato_gateway.limits import limiter as limiter_mod
    from tomato_shared.schemas import KeyAuthContext

    cp_transport = ASGITransport(app=control_plane_app)
    async with AsyncClient(transport=cp_transport, base_url="http://cp") as cp:
        t_resp = await cp.post(
            "/api/teams",
            json={
                "name": f"coalesce-{uuid.uuid4().hex[:8]}",
                "budget_inr": 100.0,
                "token_budget": 100_000,
                "default_key_rpm": 120,
            },
        )
        assert t_resp.status_code == 201
        team_data = t_resp.json()
        team_id = team_data["id"]
        key_id = team_data["api_keys"][0]["id"]
        ctx = KeyAuthContext(
            api_key_id=key_id,
            team_id=team_id,
            team_name=team_data["name"],
            routing_policy="cheapest",
            budget_inr=100.0,
            token_budget=100_000,
            rpm_limit=120,
        )

        try:
            await flush_usage_background_tasks()
            flushes_before = limiter_mod._db_flush_count

            # Record 10 rapid requests -> Redis updates immediately, Postgres stays coalesced
            for _ in range(10):
                spent, tok = await limiter_mod.record_usage(ctx, cost_inr=0.25, total_tokens=100)
            assert spent == pytest.approx(2.5, rel=1e-5)
            assert tok == 1000
            assert limiter_mod._db_flush_count == flushes_before

            # Single flush persists all 10 deltas in 1 batched DB transaction
            await flush_usage_background_tasks()
            assert limiter_mod._db_flush_count == flushes_before + 1

            async with get_session_factory()() as session:
                db_team = await session.get(Team, team_id)
                assert db_team is not None
                assert db_team.tokens_used == 1000
                assert db_team.spent_inr == pytest.approx(2.5, rel=1e-5)
        finally:
            await _cleanup_team(team_id)


async def test_live_provider_usage_matches_reported_tokens():
    """Verify live Gemini call records exact provider-reported token counts in Control Plane."""
    if "gemini" not in get_settings().configured_providers():
        pytest.skip("Gemini provider not configured")

    gw_transport = ASGITransport(app=gateway_app)
    cp_transport = ASGITransport(app=control_plane_app)
    async with (
        AsyncClient(transport=gw_transport, base_url="http://gw") as gw,
        AsyncClient(transport=cp_transport, base_url="http://cp") as cp,
    ):
        t_resp = await gw.post("/api/eval/team", json={"rpm": 60, "budget_inr": 50.0})
        api_key = t_resp.json()["api_key"]
        team_id = t_resp.json()["team_id"]
        try:
            r = await gw.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Provider": "gemini"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Say OK"}],
                    "max_tokens": 32,
                },
            )
            assert r.status_code == 200, r.text
            provider_usage = r.json()["usage"]
            expected_total = provider_usage["total_tokens"]
            assert expected_total > 0

            await flush_usage_background_tasks()
            u_resp = await cp.get(f"/api/teams/{team_id}/usage")
            assert u_resp.status_code == 200
            assert u_resp.json()["tokens_used"] == expected_total
            assert u_resp.json()["spent_inr"] > 0.0
        finally:
            await _cleanup_team(team_id)
