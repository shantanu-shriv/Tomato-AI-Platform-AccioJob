import json
import time
import uuid
from datetime import timedelta

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import update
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
    get_provider_registry,
    reset_provider_registry,
)
from tomato_gateway.resilience import get_circuit_breaker, reset_circuit_breaker
from tomato_shared import close_db, close_redis, init_db
from tomato_shared.database import get_session_factory
from tomato_shared.models import SemanticCacheEntry, Team, utcnow


class CountingMockAdapter(BaseProviderAdapter):
    def __init__(self, name: str = "mock") -> None:
        super().__init__(client=get_http_client(), timeout_seconds=5.0)
        self.name = name
        self.calls = 0

    async def chat_completion(self, model: str, payload: dict) -> ProviderCompletionResult:
        self.calls += 1
        user_text = str(payload["messages"][-1].get("content") or "")
        reply = f"Paris is the capital of France (call #{self.calls} for: {user_text[:40]})"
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
            "usage": {"prompt_tokens": 15, "completion_tokens": 12, "total_tokens": 27},
        }
        return ProviderCompletionResult(
            provider=self.name,
            model=model,
            response_json=resp,
            prompt_tokens=15,
            completion_tokens=12,
            total_tokens=27,
            provider_latency_ms=3.0,
            response_text=reply,
        )

    async def chat_completion_stream(self, model: str, payload: dict) -> ProviderStreamSession:
        raise NotImplementedError


@pytest.fixture(autouse=True)
async def setup_cache_tests():
    await init_db()
    reset_provider_registry()
    cb = reset_circuit_breaker()
    await cb.reset()
    yield
    await flush_cache_background_tasks()
    await flush_usage_background_tasks()
    await get_circuit_breaker().reset()
    await close_http_client()
    await close_redis()
    await close_db()


async def _cleanup_team(team_id: str) -> None:
    await flush_cache_background_tasks()
    await flush_usage_background_tasks()
    await clear_team_cache(team_id)
    async with get_session_factory()() as session:
        team = await session.get(Team, team_id)
        if team is not None:
            await session.delete(team)
            await session.commit()


async def test_semantic_cache_paraphrase_isolation_streaming_threshold_ttl_and_metrics():
    adapter = CountingMockAdapter("mock")
    registry = get_provider_registry()
    registry.register("mock", adapter)

    gw_transport = ASGITransport(app=gateway_app)
    cp_transport = ASGITransport(app=control_plane_app)

    async with (
        AsyncClient(transport=gw_transport, base_url="http://gw") as gw,
        AsyncClient(transport=cp_transport, base_url="http://cp") as cp,
    ):
        # Create Team A (threshold=0.88) and Team B (threshold=0.88)
        ra = await cp.post(
            "/api/teams",
            json={
                "name": f"cache-team-a-{uuid.uuid4().hex[:8]}",
                "cache_enabled": True,
                "cache_similarity_threshold": 0.88,
                "cache_ttl_seconds": 300,
            },
        )
        rb = await cp.post(
            "/api/teams",
            json={
                "name": f"cache-team-b-{uuid.uuid4().hex[:8]}",
                "cache_enabled": True,
                "cache_similarity_threshold": 0.88,
                "cache_ttl_seconds": 300,
            },
        )
        assert ra.status_code == 201 and rb.status_code == 201
        team_a, key_a = ra.json()["id"], ra.json()["initial_api_key"]
        team_b, key_b = rb.json()["id"], rb.json()["initial_api_key"]

        try:
            # 1. Team A initial prompt -> MISS (provider call #1)
            r1 = await gw.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key_a}", "X-Tomato-Provider": "mock"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "What is the capital city of France?"}],
                },
            )
            assert r1.status_code == 200
            assert r1.headers["x-tomato-cache"] == "MISS"
            assert adapter.calls == 1
            await flush_cache_background_tasks()

            # 2. Team A semantically similar paraphrase -> HIT (zero new provider call, ₹0 cost!)
            t_hit = time.perf_counter()
            r2 = await gw.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key_a}", "X-Tomato-Provider": "mock"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Tell me France's capital city"}],
                },
            )
            hit_ms = (time.perf_counter() - t_hit) * 1000.0
            print(
                f"Paraphrase cache HIT in {hit_ms:.2f} ms, "
                f"similarity={r2.headers.get('x-tomato-cache-similarity')}"
            )
            assert r2.status_code == 200
            assert r2.headers["x-tomato-cache"] == "HIT"
            assert r2.headers["x-tomato-provider"] == "cache"
            assert r2.headers["x-tomato-cost-inr"] == "0.000000"
            assert float(r2.headers["x-tomato-cache-similarity"]) >= 0.88
            assert adapter.calls == 1
            assert "call #1" in r2.json()["choices"][0]["message"]["content"]

            # 3. Team A streaming request on same topic -> HIT replayed as valid OpenAI SSE!
            saw_done = False
            streamed_text = []
            async with gw.stream(
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key_a}", "X-Tomato-Provider": "mock"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "What is the capital of France?"}],
                    "stream": True,
                },
            ) as sresp:
                assert sresp.status_code == 200
                assert sresp.headers["x-tomato-cache"] == "HIT"
                assert sresp.headers["x-tomato-provider"] == "cache"
                async for line in sresp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        saw_done = True
                        break
                    chunk = json.loads(data_str)
                    delta = chunk["choices"][0].get("delta") or {}
                    if delta.get("content"):
                        streamed_text.append(delta["content"])
            assert saw_done is True
            assert "call #1" in "".join(streamed_text)
            assert adapter.calls == 1

            # 4. Team B sends the EXACT SAME prompt -> MUST BE MISS (strict team isolation!)
            rb1 = await gw.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key_b}", "X-Tomato-Provider": "mock"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "What is the capital city of France?"}],
                },
            )
            assert rb1.status_code == 200
            assert rb1.headers["x-tomato-cache"] == "MISS"
            assert adapter.calls == 2
            assert "call #2" in rb1.json()["choices"][0]["message"]["content"]

            # 5. Raise Team A similarity threshold to 0.999 -> paraphrase is now MISS
            patch_r = await cp.patch(
                f"/api/teams/{team_a}",
                json={"cache_similarity_threshold": 0.999},
            )
            assert patch_r.status_code == 200
            r_strict = await gw.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key_a}", "X-Tomato-Provider": "mock"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Tell me France's capital city"}],
                },
            )
            assert r_strict.status_code == 200
            assert r_strict.headers["x-tomato-cache"] == "MISS"
            assert adapter.calls == 3

            # 6. TTL expiration -> expire Team A's entries in DB, exact prompt must now MISS
            await flush_cache_background_tasks()
            from tomato_gateway.cache.semantic import invalidate_l1_cache

            invalidate_l1_cache(team_a)
            async with get_session_factory()() as session:
                await session.execute(
                    update(SemanticCacheEntry)
                    .where(SemanticCacheEntry.team_id == team_a)
                    .values(expires_at=utcnow() - timedelta(seconds=5))
                )
                await session.commit()

            r_expired = await gw.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key_a}", "X-Tomato-Provider": "mock"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "What is the capital city of France?"}],
                },
            )
            assert r_expired.status_code == 200
            assert r_expired.headers["x-tomato-cache"] == "MISS"
            assert adapter.calls == 4

            # 7. Hit-rate metric in Control Plane matches exact hits/misses for Team A
            # Team A sequence: MISS (r1), HIT (r2), HIT (stream), MISS (r_strict), MISS (r_expired)
            # => hits=2, misses=3, total=5, hit_rate=0.4
            stats_resp = await cp.get(f"/api/cache/stats?team_id={team_a}")
            assert stats_resp.status_code == 200
            stats = stats_resp.json()
            assert stats["hits"] == 2
            assert stats["misses"] == 3
            assert stats["total"] == 5
            assert stats["hit_rate"] == pytest.approx(0.4, rel=1e-4)
        finally:
            await _cleanup_team(team_a)
            await _cleanup_team(team_b)


async def test_semantic_cache_fail_open_timeout(monkeypatch):
    """Verify slow semantic cache lookup fails open to miss within timeout_ms ceiling."""
    import asyncio

    from tomato_gateway.cache import semantic as semantic_mod
    from tomato_shared.redis_client import KEY_CACHE_STATS_PREFIX, get_redis

    async def _slow_embed(_text: str) -> list[float]:
        await asyncio.sleep(0.35)
        return [0.0] * 384

    monkeypatch.setattr(semantic_mod, "embed_text", _slow_embed)
    team_id = f"timeout-team-{uuid.uuid4().hex[:8]}"
    try:
        t0 = time.perf_counter()
        hit, vec = await semantic_mod.lookup_semantic_cache(
            team_id=team_id,
            model_bucket="policy:cheapest:rf:plain",
            prompt_text="What is the capital of France?",
            threshold=0.92,
            timeout_ms=30.0,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert hit is None
        assert vec == []
        assert elapsed_ms < 200.0

        await flush_cache_background_tasks()
        raw = await get_redis().hgetall(f"{KEY_CACHE_STATS_PREFIX}{team_id}")
        assert int(raw.get("timeouts", 0)) == 1
        assert int(raw.get("misses", 0)) == 1
    finally:
        await get_redis().delete(f"{KEY_CACHE_STATS_PREFIX}{team_id}")
