import json
import uuid

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from openai import APIError, AsyncOpenAI
from tomato_gateway.limits import flush_usage_background_tasks
from tomato_gateway.main import app as gateway_app
from tomato_gateway.providers import (
    AnthropicAdapter,
    MockProviderAdapter,
    close_http_client,
    get_http_client,
    get_provider_registry,
    reset_provider_registry,
)
from tomato_shared import close_db, close_redis, get_settings, init_db
from tomato_shared.database import get_session_factory
from tomato_shared.models import Team

WEATHER_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Look up the live status of a Tomato food delivery order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The Tomato order ID, e.g. ORD-101",
                    }
                },
                "required": ["order_id"],
            },
        },
    }
]


@pytest.fixture(autouse=True)
async def gateway_lifecycle():
    await init_db()
    reset_provider_registry()
    yield
    await close_http_client()
    await close_redis()
    await close_db()


async def _create_eval_key(client: AsyncClient) -> tuple[str, str]:
    resp = await client.post("/api/eval/team", json={"rpm": 120, "budget_inr": 100.0})
    assert resp.status_code == 200
    data = resp.json()
    return data["api_key"], data["team_id"]


async def _cleanup_team(team_id: str) -> None:
    await flush_usage_background_tasks()
    async with get_session_factory()() as session:
        team = await session.get(Team, team_id)
        if team is not None:
            await session.delete(team)
            await session.commit()


async def test_gateway_auth_and_models():
    transport = ASGITransport(app=gateway_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Missing key -> 401 OpenAI error
        r_missing = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_missing.status_code == 401
        assert r_missing.json()["error"]["type"] == "authentication_error"

        # Invalid key -> 401
        r_bad = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer tmt_invalid_key_12345"},
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_bad.status_code == 401

        # Valid key -> /v1/models lists auto + models
        api_key, team_id = await _create_eval_key(client)
        try:
            r_models = await client.get(
                "/v1/models", headers={"Authorization": f"Bearer {api_key}"}
            )
            assert r_models.status_code == 200
            model_ids = [m["id"] for m in r_models.json()["data"]]
            assert "auto" in model_ids
            assert len(model_ids) >= 2
        finally:
            await _cleanup_team(team_id)


async def test_gateway_mock_streaming_and_tools():
    registry = get_provider_registry()
    registry.register("mock", MockProviderAdapter(client=get_http_client(), name="mock"))

    transport = ASGITransport(app=gateway_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        api_key, team_id = await _create_eval_key(client)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "X-Tomato-Provider": "mock",
        }
        try:
            # 1. Non-streaming chat
            r1 = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": "auto", "messages": [{"role": "user", "content": "Hello Tomato"}]},
            )
            assert r1.status_code == 200
            body = r1.json()
            assert body["object"] == "chat.completion"
            assert "Hello Tomato" in body["choices"][0]["message"]["content"]
            assert body["usage"]["total_tokens"] > 0
            assert r1.headers["x-tomato-provider"] == "mock"

            # 2. SSE streaming
            chunks: list[dict] = []
            saw_done = False
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Stream biryani update"}],
                    "stream": True,
                },
            ) as stream_resp:
                assert stream_resp.status_code == 200
                assert "text/event-stream" in stream_resp.headers["content-type"]
                async for line in stream_resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if payload_str == "[DONE]":
                        saw_done = True
                        break
                    chunks.append(json.loads(payload_str))
            assert saw_done is True
            full_text = "".join(
                (c["choices"][0]["delta"].get("content") or "")
                for c in chunks
                if c.get("choices")
            )
            assert "Stream biryani update" in full_text

            # 3. Tool call (non-streaming + follow-up)
            r_tool = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Check order ORD-101"}],
                    "tools": WEATHER_TOOL,
                },
            )
            assert r_tool.status_code == 200
            tc = r_tool.json()["choices"][0]["message"]["tool_calls"][0]
            assert tc["function"]["name"] == "get_order_status"
            assert tc["id"].startswith("call_")
        finally:
            await _cleanup_team(team_id)


async def test_anthropic_adapter_translation():
    """Verify Anthropic adapter normalizes Messages API JSON & SSE into OpenAI format."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert request.headers["x-api-key"] == "sk-ant-test"
        assert body["system"] == "Be concise."
        if body.get("stream"):
            sse = (
                'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":12}}}\n\n'
                'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Namaste"}}\n\n'
                'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}\n\n'
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "id": "msg_123",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "get_order_status",
                        "input": {"order_id": "ORD-101"},
                    }
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 15, "output_tokens": 9},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
        adapter = AnthropicAdapter("sk-ant-test", "https://api.anthropic.com", mock_client)
        res = await adapter.chat_completion(
            "claude-3-5-haiku-latest",
            {
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Check ORD-101"},
                ],
                "tools": WEATHER_TOOL,
            },
        )
        assert res.tool_calls_count == 1
        assert res.prompt_tokens == 15
        assert res.completion_tokens == 9
        assert res.response_json["choices"][0]["finish_reason"] == "tool_calls"

        stream_sess = await adapter.chat_completion_stream(
            "claude-3-5-haiku-latest",
            {
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Hi"},
                ]
            },
        )
        collected = [line async for line in stream_sess.chunks]
        assert collected[-1] == "data: [DONE]\n\n"
        assert stream_sess.response_text == "Namaste"
        assert stream_sess.prompt_tokens == 12
        assert stream_sess.completion_tokens == 4


async def test_gemini_thought_signature_redis_cross_worker_recovery():
    """Verify Gemini thought_signature survives L1 eviction across Gateway workers via Redis."""
    from tomato_gateway.providers.openai_compat import (
        _GEMINI_TOOL_EXTRA_CACHE,
        _reattach_gemini_thought_signatures,
        _remember_gemini_extra,
        flush_gemini_extra_tasks,
    )
    from tomato_shared.redis_client import KEY_GEMINI_TC_PREFIX, get_redis

    tc_id = f"call_gem_{uuid.uuid4().hex[:12]}"
    extra = {"google": {"thought_signature": "sig_worker_1_abc123"}}
    try:
        _remember_gemini_extra(tc_id, extra)
        await flush_gemini_extra_tasks()

        # Simulate Turn 2 landing on a different Uvicorn worker (empty local L1 dict)
        _GEMINI_TOOL_EXTRA_CACHE.pop(tc_id, None)
        assert tc_id not in _GEMINI_TOOL_EXTRA_CACHE

        patched = await _reattach_gemini_thought_signatures(
            [
                {"role": "user", "content": "Check ORD-1001"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {"name": "lookup_order", "arguments": '{"order_id":"ORD-1001"}'},
                        }
                    ],
                },
            ]
        )
        assert patched[1]["tool_calls"][0]["extra_content"] == extra
        # Re-warmed L1 on the second worker
        assert _GEMINI_TOOL_EXTRA_CACHE[tc_id] == extra
    finally:
        _GEMINI_TOOL_EXTRA_CACHE.pop(tc_id, None)
        await get_redis().delete(f"{KEY_GEMINI_TC_PREFIX}{tc_id}")


async def test_live_multi_provider_chat_streaming_and_tools():
    """
    Live end-to-end verification across all configured real LLM providers:
    - Chat completion
    - SSE streaming via official OpenAI SDK
    - Tool calling
    """
    real_providers = [p for p in get_settings().configured_providers() if p != "mock"]
    if len(real_providers) < 2:
        pytest.skip("Need at least 2 real providers configured in .env for live M1 test")

    transport = ASGITransport(app=gateway_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        api_key, team_id = await _create_eval_key(client)
        succeeded_providers: list[str] = []
        stream_succeeded: list[str] = []
        tool_succeeded: list[str] = []

        try:
            for provider in real_providers:
                # 1. Non-streaming chat
                r = await client.post(
                    "/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "X-Tomato-Provider": provider,
                    },
                    json={
                        "model": "auto",
                        "messages": [{"role": "user", "content": "Reply with exactly one word: PONG"}],
                        "max_tokens": 128,
                        "temperature": 0,
                    },
                )
                print(f"[{provider}] chat status={r.status_code} model={r.headers.get('x-tomato-model')}")
                if r.status_code == 200:
                    data = r.json()
                    assert data["choices"][0]["message"]["content"]
                    assert data["usage"]["total_tokens"] > 0
                    succeeded_providers.append(provider)

                # 2. SSE streaming via official OpenAI Python SDK
                sdk = AsyncOpenAI(
                    api_key=api_key,
                    base_url="http://test/v1",
                    max_retries=0,
                    http_client=AsyncClient(
                        transport=transport,
                        headers={"X-Tomato-Provider": provider},
                    ),
                )
                try:
                    stream = await sdk.chat.completions.create(
                        model="auto",
                        messages=[{"role": "user", "content": "Count 1 2 3"}],
                        max_tokens=512,
                        stream=True,
                    )
                    parts: list[str] = []
                    async for chunk in stream:
                        if chunk.choices and chunk.choices[0].delta.content:
                            parts.append(chunk.choices[0].delta.content)
                    if "".join(parts).strip():
                        stream_succeeded.append(provider)
                except (APIError, httpx.HTTPError) as exc:
                    print(f"[{provider}] stream error: {exc}")

                # 3. Tool call
                r_tool = await client.post(
                    "/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "X-Tomato-Provider": provider,
                    },
                    json={
                        "model": "auto",
                        "messages": [
                            {
                                "role": "user",
                                "content": "Use the get_order_status tool to check order ORD-777.",
                            }
                        ],
                        "tools": WEATHER_TOOL,
                        "tool_choice": "auto",
                        "max_tokens": 256,
                    },
                )
                print(f"[{provider}] tool status={r_tool.status_code}")
                if r_tool.status_code == 200:
                    msg = r_tool.json()["choices"][0]["message"]
                    if msg.get("tool_calls"):
                        assert msg["tool_calls"][0]["function"]["name"] == "get_order_status"
                        tool_succeeded.append(provider)

            print(
                f"LIVE SUMMARY -> chat={succeeded_providers}, "
                f"stream={stream_succeeded}, tools={tool_succeeded}"
            )
            assert len(succeeded_providers) >= 2, f"Expected >=2 working providers, got {succeeded_providers}"
            assert len(stream_succeeded) >= 2, f"Expected >=2 streaming providers, got {stream_succeeded}"
            assert len(tool_succeeded) >= 2, f"Expected >=2 tool-calling providers, got {tool_succeeded}"
        finally:
            await _cleanup_team(team_id)
