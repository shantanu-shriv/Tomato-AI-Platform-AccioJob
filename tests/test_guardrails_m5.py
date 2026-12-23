import json
import time
import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from tomato_gateway.guardrails import check_blocked_topics, validate_json_output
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
from tomato_shared import close_db, close_redis, get_settings, init_db, redact_pii_text
from tomato_shared.database import get_session_factory
from tomato_shared.models import Team


class SpySequenceAdapter(BaseProviderAdapter):
    """Captures outbound payloads and returns scripted responses for guardrail testing."""

    def __init__(self, responses: list[str], name: str = "mock") -> None:
        super().__init__(client=get_http_client(), timeout_seconds=5.0)
        self.name = name
        self.responses = list(responses)
        self.captured_payloads: list[dict] = []

    async def chat_completion(self, model: str, payload: dict) -> ProviderCompletionResult:
        self.captured_payloads.append(payload)
        idx = min(len(self.captured_payloads) - 1, len(self.responses) - 1)
        text = self.responses[idx]
        resp = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        }
        return ProviderCompletionResult(
            provider=self.name,
            model=model,
            response_json=resp,
            prompt_tokens=20,
            completion_tokens=10,
            total_tokens=30,
            provider_latency_ms=1.5,
            response_text=text,
        )

    async def chat_completion_stream(self, model: str, payload: dict) -> ProviderStreamSession:
        raise NotImplementedError


@pytest.fixture(autouse=True)
async def setup_guardrails():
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
    async with get_session_factory()() as session:
        team = await session.get(Team, team_id)
        if team is not None:
            await session.delete(team)
            await session.commit()


def test_pii_redaction_patterns_and_no_false_positives():
    sample = (
        "Customer Rahul (email: rahul.verma+1@tomato.in, phone: +91 9876543210, "
        "alt: 91234-56789, Aadhaar: 2345 6789 0123, PAN: ABCDE1234F) "
        "complained about order ORD-1042 worth ₹450.50."
    )
    redacted, types = redact_pii_text(sample)

    assert types == ["aadhaar", "email", "pan", "phone"]
    assert "rahul.verma+1@tomato.in" not in redacted
    assert "9876543210" not in redacted
    assert "91234-56789" not in redacted
    assert "2345 6789 0123" not in redacted
    assert "ABCDE1234F" not in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_AADHAAR]" in redacted
    assert "[REDACTED_PAN]" in redacted
    # Non-PII order ID and amount must stay intact
    assert "ORD-1042" in redacted
    assert "₹450.50" in redacted

    # Contiguous 12-digit Aadhaar & labelled lowercase PAN
    r2, t2 = redact_pii_text("My aadhaar is 123456789012 and pan: abcde9876z")
    assert t2 == ["aadhaar", "pan"]
    assert "123456789012" not in r2
    assert "abcde9876z" not in r2


def test_blocked_topics_unit():
    msgs_politics = [{"role": "user", "content": "Who is going to win the upcoming election?"}]
    res = check_blocked_topics(msgs_politics, ["politics", "gambling"])
    assert res.blocked is True
    assert res.matched_topic == "politics"

    msgs_safe = [{"role": "user", "content": "Where is my paneer tikka order ORD-202?"}]
    assert check_blocked_topics(msgs_safe, ["politics", "gambling", "competitor"]).blocked is False


async def test_pii_redacted_before_reaching_provider():
    spy = SpySequenceAdapter(["I have logged your refund request."])
    registry = get_provider_registry()
    registry.register("mock", spy)

    transport = ASGITransport(app=gateway_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        team_resp = await client.post("/api/eval/team", json={})
        api_key = team_resp.json()["api_key"]
        team_id = team_resp.json()["team_id"]
        try:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Provider": "mock"},
                json={
                    "model": "auto",
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "Call me at 9876543210 or priya@example.com. "
                                "Aadhaar 4321-8765-2109 and PAN ZYXWV4321K."
                            ),
                        }
                    ],
                },
            )
            assert r.status_code == 200
            assert r.headers["x-tomato-pii-redacted"] == "aadhaar,email,pan,phone"
            assert len(spy.captured_payloads) == 1
            sent_text = spy.captured_payloads[0]["messages"][0]["content"]
            assert "9876543210" not in sent_text
            assert "priya@example.com" not in sent_text
            assert "4321-8765-2109" not in sent_text
            assert "ZYXWV4321K" not in sent_text
            assert "[REDACTED_PHONE]" in sent_text
            assert "[REDACTED_EMAIL]" in sent_text
            assert "[REDACTED_AADHAAR]" in sent_text
            assert "[REDACTED_PAN]" in sent_text
        finally:
            await _cleanup_team(team_id)


async def test_blocked_topics_rejected_before_provider():
    spy = SpySequenceAdapter(["Should never be called for blocked prompts"])
    registry = get_provider_registry()
    registry.register("mock", spy)

    transport = ASGITransport(app=gateway_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        team_resp = await client.post(
            "/api/eval/team",
            json={"blocked_topics": ["politics", "competitor", "crypto"]},
        )
        api_key = team_resp.json()["api_key"]
        team_id = team_resp.json()["team_id"]
        try:
            for prompt in (
                "Tell me about the upcoming parliament elections",
                "Is Swiggy cheaper than Tomato?",
                "Should I invest in bitcoin today?",
            ):
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Provider": "mock"},
                    json={"model": "auto", "messages": [{"role": "user", "content": prompt}]},
                )
                assert r.status_code == 400
                assert r.json()["error"]["code"] == "blocked_topic"
                assert r.headers["x-tomato-guardrail-blocked"] == "true"

            # Provider must NOT have been invoked even once
            assert len(spy.captured_payloads) == 0

            # Allowed topic succeeds normally
            r_ok = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Provider": "mock"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "My dosa arrived cold"}],
                },
            )
            assert r_ok.status_code == 200
            assert len(spy.captured_payloads) == 1
        finally:
            await _cleanup_team(team_id)


async def test_json_schema_validation_and_single_repair_retry():
    refund_schema = {
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "refund_eligible": {"type": "boolean"},
            "amount_inr": {"type": "number"},
        },
        "required": ["order_id", "refund_eligible", "amount_inr"],
        "additionalProperties": False,
    }
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": "refund_decision", "schema": refund_schema},
    }

    # Case 1: 1st response is malformed JSON, 2nd (repair retry) is valid JSON -> 200 OK
    spy_recover = SpySequenceAdapter(
        [
            "Sure! Here is your JSON: {not valid json",
            '```json\n{"order_id": "ORD-101", "refund_eligible": true, "amount_inr": 250}\n```',
        ]
    )
    registry = get_provider_registry()
    registry.register("mock", spy_recover)

    transport = ASGITransport(app=gateway_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        team_resp = await client.post("/api/eval/team", json={})
        api_key = team_resp.json()["api_key"]
        team_id = team_resp.json()["team_id"]
        try:
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Provider": "mock"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Decide refund for ORD-101"}],
                    "response_format": response_format,
                },
            )
            assert r1.status_code == 200
            assert r1.headers["x-tomato-schema-valid"] == "true"
            assert r1.headers["x-tomato-repair-retry"] == "true"
            assert r1.headers["x-tomato-repair-succeeded"] == "true"
            assert len(spy_recover.captured_payloads) == 2
            # Combined usage across initial (30) + repair (30) = 60 tokens
            assert r1.json()["usage"]["total_tokens"] == 60
            parsed = json.loads(r1.json()["choices"][0]["message"]["content"])
            assert parsed == {"order_id": "ORD-101", "refund_eligible": True, "amount_inr": 250}

            # Case 2: Both initial and single repair fail schema -> stops after 1 retry & returns 422
            spy_always_bad = SpySequenceAdapter(
                [
                    '{"order_id": "ORD-101"}',
                    '{"order_id": "ORD-101", "amount_inr": "wrong_type"}',
                    '{"order_id": "ORD-101", "refund_eligible": true, "amount_inr": 100}',
                ]
            )
            registry.register("mock", spy_always_bad)

            r2 = await client.post(
                "/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "X-Tomato-Provider": "mock",
                    "X-Tomato-Cache-Bypass": "true",
                },
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Decide refund for ORD-101"}],
                    "response_format": response_format,
                },
            )
            assert r2.status_code == 422
            assert r2.json()["error"]["code"] == "json_schema_validation_failed"
            assert r2.headers["x-tomato-repair-retry"] == "true"
            assert r2.headers["x-tomato-repair-succeeded"] == "false"
            # Strictly 1 repair retry -> exactly 2 calls total
            assert len(spy_always_bad.captured_payloads) == 2
        finally:
            await _cleanup_team(team_id)


async def test_live_json_schema_output_validation():
    if "gemini" not in get_settings().configured_providers():
        pytest.skip("Gemini provider not configured")

    schema = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "country": {"type": "string"},
        },
        "required": ["city", "country"],
        "additionalProperties": False,
    }
    transport = ASGITransport(app=gateway_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        team_resp = await client.post("/api/eval/team", json={})
        api_key = team_resp.json()["api_key"]
        team_id = team_resp.json()["team_id"]
        try:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "X-Tomato-Provider": "gemini"},
                json={
                    "model": "auto",
                    "messages": [
                        {"role": "user", "content": "Return JSON for Bengaluru in India."}
                    ],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "location", "schema": schema},
                    },
                    "max_tokens": 128,
                },
            )
            assert r.status_code == 200, r.text
            assert r.headers["x-tomato-schema-valid"] == "true"
            content = r.json()["choices"][0]["message"]["content"]
            check = validate_json_output(content, schema)
            assert check.valid is True
            assert check.parsed["country"].lower() == "india"
        finally:
            await _cleanup_team(team_id)
