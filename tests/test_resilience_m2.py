import asyncio
import time

import pytest
from httpx import ASGITransport, AsyncClient
from tomato_gateway.limits import flush_usage_background_tasks
from tomato_gateway.main import app as gateway_app
from tomato_gateway.providers import (
    BaseProviderAdapter,
    MockProviderAdapter,
    ProviderCompletionResult,
    ProviderError,
    ProviderStreamSession,
    close_http_client,
    get_http_client,
    reset_provider_registry,
)
from tomato_gateway.resilience import (
    CircuitBreakerManager,
    ResilientDispatcher,
    get_circuit_breaker,
    parse_chaos_fail_providers,
    reset_circuit_breaker,
)
from tomato_shared import close_db, close_redis, get_settings, init_db
from tomato_shared.config import Settings
from tomato_shared.database import get_session_factory
from tomato_shared.models import Team


class FailingAdapter(BaseProviderAdapter):
    def __init__(self, name: str, status_code: int = 503, fail_times: int = 999) -> None:
        super().__init__(client=get_http_client(), timeout_seconds=5.0)
        self.name = name
        self.status_code = status_code
        self.fail_times = fail_times
        self.calls = 0
        self._mock = MockProviderAdapter(client=get_http_client(), name=name)

    async def chat_completion(self, model: str, payload: dict) -> ProviderCompletionResult:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ProviderError(
                provider=self.name,
                message=f"Synthetic error {self.status_code}",
                status_code=self.status_code,
                retryable=self.status_code in (408, 429) or self.status_code >= 500,
            )
        return await self._mock.chat_completion(model, payload)

    async def chat_completion_stream(self, model: str, payload: dict) -> ProviderStreamSession:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ProviderError(
                provider=self.name,
                message=f"Synthetic stream error {self.status_code}",
                status_code=self.status_code,
                retryable=self.status_code in (408, 429) or self.status_code >= 500,
            )
        return await self._mock.chat_completion_stream(model, payload)


@pytest.fixture(autouse=True)
async def setup_resilience():
    await init_db()
    reset_provider_registry()
    cb = reset_circuit_breaker()
    await cb.reset()
    yield
    await get_circuit_breaker().reset()
    await close_http_client()
    await close_redis()
    await close_db()


def test_chaos_header_parsing():
    assert parse_chaos_fail_providers(None) == set()
    assert parse_chaos_fail_providers("") == set()
    assert parse_chaos_fail_providers("fail-provider=gemini") == {"gemini"}
    assert parse_chaos_fail_providers("fail-provider = OpenRouter") == {"openrouter"}
    assert parse_chaos_fail_providers("fail-provider=groq, fail-provider=openai") == {
        "groq",
        "openai",
    }


async def test_circuit_breaker_lifecycle_and_ewma():
    cb = CircuitBreakerManager(
        failure_threshold=3,
        recovery_timeout_seconds=0.25,
        l1_ttl_seconds=0.05,
    )
    await cb.reset("test_prov")

    snap = await cb.get_snapshot("test_prov")
    assert snap.state == "closed"
    assert snap.consecutive_failures == 0

    await cb.record_failure("test_prov")
    await cb.record_failure("test_prov")
    assert (await cb.get_snapshot("test_prov")).state == "closed"

    # 3rd failure trips circuit open
    snap_open = await cb.record_failure("test_prov")
    assert snap_open.state == "open"
    assert snap_open.consecutive_failures == 3

    # Wait for recovery timeout -> transitions to half_open
    await asyncio.sleep(0.3)
    snap_half = await cb.get_snapshot("test_prov")
    assert snap_half.state == "half_open"

    # Probe failure re-opens immediately
    snap_reopen = await cb.record_failure("test_prov")
    assert snap_reopen.state == "open"

    # Wait again -> probe success closes circuit & records EWMA latency
    await asyncio.sleep(0.3)
    await cb.record_success("test_prov", latency_ms=200.0)
    await cb.record_success("test_prov", latency_ms=100.0)
    snap_closed = await cb.get_snapshot("test_prov")
    assert snap_closed.state == "closed"
    assert snap_closed.consecutive_failures == 0
    assert snap_closed.ewma_latency_ms == pytest.approx(170.0, rel=1e-2)

    await cb.reset("test_prov")


async def test_retries_fallback_streaming_and_circuit_skip():
    # Isolated 2-provider registry: groq (cheapest) -> gemini (fallback)
    settings = Settings(
        GROQ_API_KEY="dummy_groq",
        GEMINI_API_KEY="dummy_gemini",
        OPENAI_API_KEY="",
        ANTHROPIC_API_KEY="",
        OPENROUTER_API_KEY="",
        ENABLE_MOCK_PROVIDER=False,
    )
    registry = reset_provider_registry(settings=settings)
    failing_groq = FailingAdapter("groq", status_code=503, fail_times=999)
    healthy_gemini = MockProviderAdapter(client=get_http_client(), name="gemini")
    registry.register("groq", failing_groq)
    registry.register("gemini", healthy_gemini)

    cb = reset_circuit_breaker(failure_threshold=2, recovery_timeout_seconds=30.0)
    await cb.reset("groq")
    await cb.reset("gemini")
    dispatcher = ResilientDispatcher(
        registry=registry,
        circuit_breaker=cb,
        base_backoff_seconds=0.01,
    )
    payload = {"messages": [{"role": "user", "content": "Where is my order?"}]}

    # 1. 503 on groq -> retries once (2 attempts) then fails over to gemini (3rd attempt)
    out1 = await dispatcher.dispatch(policy="cheapest", requested_model="auto", payload=payload)
    assert out1.result.provider == "gemini"
    assert out1.fallback_used is True
    assert out1.failed_providers == ["groq"]
    assert failing_groq.calls == 2

    # 2. Streaming failover on 429 -> immediate failover (no retry delay on 429 with fallback)
    failing_groq.status_code = 429
    calls_before = failing_groq.calls
    stream_out = await dispatcher.dispatch_stream(
        policy="cheapest", requested_model="auto", payload=payload
    )
    assert stream_out.session.provider == "gemini"
    assert stream_out.fallback_used is True
    assert stream_out.failed_providers == ["groq"]
    assert failing_groq.calls == calls_before + 1  # No extra retry on 429 when fallback exists
    chunks = [c async for c in stream_out.session.chunks]
    assert chunks[-1] == "data: [DONE]\n\n"

    # 3. Groq now hit failure_threshold=2 -> circuit is OPEN -> next request skips groq entirely!
    assert (await cb.get_snapshot("groq")).state == "open"
    calls_before = failing_groq.calls
    out3 = await dispatcher.dispatch(policy="cheapest", requested_model="auto", payload=payload)
    assert out3.result.provider == "gemini"
    assert out3.attempts == 1
    assert failing_groq.calls == calls_before

    await cb.reset("groq")
    await cb.reset("gemini")


async def test_chaos_isolation_and_per_route_policies():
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
    cb = reset_circuit_breaker(failure_threshold=2, recovery_timeout_seconds=30.0)
    await cb.reset("groq")
    await cb.reset("gemini")

    # Seed EWMA latency so gemini is much faster than groq
    await cb.record_success("groq", latency_ms=950.0)
    await cb.record_success("gemini", latency_ms=80.0)

    transport = ASGITransport(app=gateway_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        team_resp = await client.post("/api/eval/team", json={})
        api_key = team_resp.json()["api_key"]
        team_id = team_resp.json()["team_id"]
        try:
            # Per-route policy: cheapest -> groq
            r_cheap = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Policy": "cheapest"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_cheap.status_code == 200
            assert r_cheap.headers["x-tomato-provider"] == "groq"

            # Per-route policy: fastest -> gemini (live EWMA 80ms < 950ms)
            r_fast = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Policy": "fastest"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_fast.status_code == 200
            assert r_fast.headers["x-tomato-provider"] == "gemini"

            # Per-route policy: best_quality -> gemini (gemini-3.5-flash score 92 > groq 88)
            r_best = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Policy": "best_quality"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_best.status_code == 200
            assert r_best.headers["x-tomato-provider"] == "gemini"

            # Repeated chaos failing groq must succeed via gemini & NOT open groq's circuit breaker
            for _ in range(4):
                r_chaos = await client.post(
                    "/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "X-Tomato-Policy": "cheapest",
                        "X-Tomato-Chaos": "fail-provider=groq",
                    },
                    json={"model": "auto", "messages": [{"role": "user", "content": "chaos test"}]},
                )
                assert r_chaos.status_code == 200
                assert r_chaos.headers["x-tomato-provider"] == "gemini"
                assert r_chaos.headers["x-tomato-fallback-used"] == "true"
                assert "groq" in r_chaos.headers["x-tomato-failed-providers"]

            assert (await cb.get_snapshot("groq")).state == "closed"
            assert (await cb.get_snapshot("groq")).consecutive_failures == 0
        finally:
            await flush_usage_background_tasks()
            async with get_session_factory()() as session:
                team = await session.get(Team, team_id)
                if team:
                    await session.delete(team)
                    await session.commit()
            await cb.reset("groq")
            await cb.reset("gemini")


async def test_timeout_immediate_failover_deadline_retry_after_and_structured_timeout():
    """Verify immediate failover on 504 timeout, overall deadline cap, Retry-After, and structured timeout."""
    from tomato_gateway.errors import GatewayError
    from tomato_gateway.providers.base import build_provider_timeout, parse_retry_after_seconds

    # 1. Structured timeout keeps fast 5s connect while preserving full read budget
    t = build_provider_timeout(30.0)
    assert t.connect == 5.0
    assert t.read == 30.0
    assert parse_retry_after_seconds({"Retry-After": "1.5"}) == 1.5
    assert parse_retry_after_seconds({"retry-after": "invalid"}) is None

    # 2. 504 timeout fails over IMMEDIATELY when a healthy fallback exists (1 attempt on primary, 1 on backup)
    settings = Settings(
        GROQ_API_KEY="dummy_groq",
        GEMINI_API_KEY="dummy_gemini",
        OPENAI_API_KEY="",
        ANTHROPIC_API_KEY="",
        OPENROUTER_API_KEY="",
        ENABLE_MOCK_PROVIDER=False,
    )
    registry = reset_provider_registry(settings=settings)
    cb = CircuitBreakerManager(failure_threshold=5, recovery_timeout_seconds=10.0)
    await cb.reset("groq")
    await cb.reset("gemini")

    primary = FailingAdapter("groq", status_code=504, fail_times=5)
    backup = FailingAdapter("gemini", fail_times=0)
    registry.register("groq", primary)
    registry.register("gemini", backup)

    dispatcher = ResilientDispatcher(registry, cb, base_backoff_seconds=0.01)
    out = await dispatcher.dispatch(
        policy="cheapest",
        requested_model="auto",
        payload={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert out.result.provider == "gemini"
    assert out.fallback_used is True
    assert primary.calls == 1
    assert backup.calls == 1
    assert out.attempts == 2

    # 3. Overall request deadline stops hanging providers cleanly with HTTP 504
    class HangingAdapter(BaseProviderAdapter):
        def __init__(self, name: str) -> None:
            super().__init__(client=get_http_client(), timeout_seconds=5.0)
            self.name = name

        async def chat_completion(self, model: str, payload: dict) -> ProviderCompletionResult:
            await asyncio.sleep(2.0)
            raise AssertionError("Should have been cut off by overall deadline")

        async def chat_completion_stream(self, model: str, payload: dict) -> ProviderStreamSession:
            await asyncio.sleep(2.0)
            raise AssertionError("Should have been cut off by overall deadline")

    registry.register("groq", HangingAdapter("groq"))
    registry.register("gemini", HangingAdapter("gemini"))
    bounded = ResilientDispatcher(
        registry, cb, base_backoff_seconds=0.01, total_timeout_seconds=0.15
    )
    t0 = time.perf_counter()
    with pytest.raises(GatewayError) as exc_info:
        await bounded.dispatch(
            policy="cheapest",
            requested_model="auto",
            payload={"messages": [{"role": "user", "content": "hi"}]},
        )
    elapsed = time.perf_counter() - t0
    assert exc_info.value.status_code == 504
    assert elapsed < 1.0
    await cb.reset("groq")
    await cb.reset("gemini")


async def test_404_capability_failover_and_midstream_circuit_breaker_failure():
    """Verify 404/tool-capability 400 failover and mid-stream SSE error CB recording."""
    settings = Settings(
        GROQ_API_KEY="dummy_groq",
        GEMINI_API_KEY="dummy_gemini",
        OPENAI_API_KEY="",
        ANTHROPIC_API_KEY="",
        OPENROUTER_API_KEY="",
        ENABLE_MOCK_PROVIDER=False,
    )
    registry = reset_provider_registry(settings=settings)
    cb = CircuitBreakerManager(failure_threshold=2, recovery_timeout_seconds=10.0)
    await cb.reset("groq")
    await cb.reset("gemini")

    # 1. HTTP 404 (retired model) fails over immediately in 1 attempt
    retired = FailingAdapter("groq", status_code=404, fail_times=5)
    backup = FailingAdapter("gemini", fail_times=0)
    registry.register("groq", retired)
    registry.register("gemini", backup)

    dispatcher = ResilientDispatcher(registry, cb, base_backoff_seconds=0.01)
    out_404 = await dispatcher.dispatch(
        policy="cheapest",
        requested_model="auto",
        payload={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert out_404.result.provider == "gemini"
    assert out_404.fallback_used is True
    assert retired.calls == 1

    # 2. Tool-capability 400 fails over immediately instead of returning 400
    await cb.reset("groq")

    class NoToolsAdapter(BaseProviderAdapter):
        def __init__(self, name: str) -> None:
            super().__init__(client=get_http_client(), timeout_seconds=5.0)
            self.name = name
            self.calls = 0

        async def chat_completion(self, model: str, payload: dict) -> ProviderCompletionResult:
            self.calls += 1
            raise ProviderError(
                provider=self.name,
                message="No endpoints found that support tool use.",
                status_code=400,
                retryable=False,
            )

        async def chat_completion_stream(self, model: str, payload: dict) -> ProviderStreamSession:
            async def _broken():
                yield 'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                raise RuntimeError("upstream TCP reset")

            return ProviderStreamSession(provider=self.name, model=model, chunks=_broken())

    no_tools = NoToolsAdapter("groq")
    registry.register("groq", no_tools)
    out_cap = await dispatcher.dispatch(
        policy="cheapest",
        requested_model="auto",
        payload={"messages": [{"role": "user", "content": "check order"}]},
    )
    assert out_cap.result.provider == "gemini"
    assert out_cap.fallback_used is True
    assert no_tools.calls == 1

    # 3. Mid-stream SSE crash records CB failure and yields graceful error + [DONE]
    await cb.reset("groq")
    stream_out = await dispatcher.dispatch_stream(
        policy="cheapest",
        requested_model="auto",
        payload={"messages": [{"role": "user", "content": "stream"}]},
        pinned_provider="groq",
    )
    chunks = [line async for line in stream_out.session.chunks]
    assert any("stream_interrupted" in c for c in chunks)
    assert chunks[-1] == "data: [DONE]\n\n"
    assert (await cb.get_snapshot("groq")).consecutive_failures == 1

    await cb.reset("groq")
    await cb.reset("gemini")


async def test_live_chaos_failover_across_all_eval_providers():
    """
    Simulates the exact automated grading chaos test:
    For EVERY provider returned by GET /api/eval/providers, sending
    X-Tomato-Chaos: fail-provider=<provider> must STILL SUCCEED (non-streaming & SSE).
    """
    real_providers = [p for p in get_settings().configured_providers() if p != "mock"]
    if len(real_providers) < 2:
        pytest.skip("Need at least 2 real providers configured in .env")

    transport = ASGITransport(app=gateway_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        prov_resp = await client.get("/api/eval/providers")
        assert prov_resp.status_code == 200
        providers = prov_resp.json()["providers"]
        assert len(providers) >= 2

        team_resp = await client.post("/api/eval/team", json={})
        api_key = team_resp.json()["api_key"]
        team_id = team_resp.json()["team_id"]
        try:
            for failed_p in providers:
                # Non-streaming chaos failover
                r = await client.post(
                    "/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "X-Tomato-Chaos": f"fail-provider={failed_p}",
                    },
                    json={
                        "model": "auto",
                        "messages": [{"role": "user", "content": "Reply with one word: OK"}],
                        "max_tokens": 128,
                    },
                )
                print(
                    f"[CHAOS fail={failed_p}] status={r.status_code} "
                    f"served_by={r.headers.get('x-tomato-provider')} "
                    f"fallback={r.headers.get('x-tomato-fallback-used')}"
                )
                assert r.status_code == 200, r.text
                assert r.headers["x-tomato-provider"] != failed_p
                assert r.json()["choices"][0]["message"]["content"]

                # Streaming chaos failover
                saw_done = False
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "X-Tomato-Chaos": f"fail-provider={failed_p}",
                    },
                    json={
                        "model": "auto",
                        "messages": [{"role": "user", "content": "Say HI"}],
                        "max_tokens": 128,
                        "stream": True,
                    },
                ) as sresp:
                    assert sresp.status_code == 200
                    assert sresp.headers["x-tomato-provider"] != failed_p
                    async for line in sresp.aiter_lines():
                        if line.strip() == "data: [DONE]":
                            saw_done = True
                            break
                assert saw_done is True
        finally:
            await flush_usage_background_tasks()
            async with get_session_factory()() as session:
                team = await session.get(Team, team_id)
                if team:
                    await session.delete(team)
                    await session.commit()
