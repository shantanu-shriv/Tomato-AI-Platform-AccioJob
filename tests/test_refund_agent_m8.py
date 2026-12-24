import json
import time
import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from tomato_control_plane.main import app as control_plane_app
from tomato_gateway.cache import flush_cache_background_tasks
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
from tomato_gateway.tracing import flush_trace_publish_tasks
from tomato_refund_agent.agent import TomatoRefundAgent, ensure_refund_agent_bootstrap
from tomato_refund_agent.orders_db import seed_mock_orders
from tomato_shared import close_db, close_redis, get_settings, init_db
from tomato_shared.config import Settings
from tomato_shared.database import get_session_factory
from tomato_shared.models import MockRefund
from tomato_trace_worker.consumer import TraceConsumer


class ScriptedRefundLLMAdapter(BaseProviderAdapter):
    """
    Deterministic multi-turn tool-calling LLM adapter simulating an agent resolving
    either an eligible refund (ORD-1001) or an abuse escalation (ORD-1003).
    """

    def __init__(self, scenario: str = "refund", name: str = "mock") -> None:
        super().__init__(client=get_http_client(), timeout_seconds=5.0)
        self.name = name
        self.scenario = scenario
        self.turn = 0
        self.seen_messages: list[list[dict]] = []

    async def chat_completion(self, model: str, payload: dict) -> ProviderCompletionResult:
        self.turn += 1
        self.seen_messages.append(payload["messages"])

        tool_calls: list[dict] = []
        content: str | None = None

        if self.scenario == "refund":
            if self.turn == 1:
                tool_calls = [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup_order",
                            "arguments": json.dumps({"order_id": "ORD-1001"}),
                        },
                    }
                ]
            elif self.turn == 2:
                tool_calls = [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "get_customer_history",
                            "arguments": json.dumps({"customer_id": "CUST-101"}),
                        },
                    },
                    {
                        "id": "call_3",
                        "type": "function",
                        "function": {
                            "name": "check_refund_eligibility",
                            "arguments": json.dumps(
                                {"order_id": "ORD-1001", "issue_type": "late_delivery"}
                            ),
                        },
                    },
                ]
            elif self.turn == 3:
                tool_calls = [
                    {
                        "id": "call_4",
                        "type": "function",
                        "function": {
                            "name": "issue_refund",
                            "arguments": json.dumps(
                                {
                                    "order_id": "ORD-1001",
                                    "amount_inr": 500.0,
                                    "reason": "VIP order delayed by 43 minutes",
                                }
                            ),
                        },
                    }
                ]
            else:
                content = "We have approved a full ₹500 refund for your delayed order ORD-1001."
        else:
            # Abuse escalation on ORD-1003
            if self.turn == 1:
                tool_calls = [
                    {
                        "id": "call_e1",
                        "type": "function",
                        "function": {
                            "name": "check_refund_eligibility",
                            "arguments": json.dumps(
                                {"order_id": "ORD-1003", "issue_type": "other"}
                            ),
                        },
                    }
                ]
            elif self.turn == 2:
                tool_calls = [
                    {
                        "id": "call_e2",
                        "type": "function",
                        "function": {
                            "name": "escalate_to_human",
                            "arguments": json.dumps(
                                {
                                    "order_id": "ORD-1003",
                                    "summary": "High past refund ratio (6/8 orders, trust=0.35)",
                                }
                            ),
                        },
                    }
                ]
            else:
                content = "Your request for ORD-1003 has been escalated to our support specialist team."

        message: dict = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls

        resp = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }
            ],
            "usage": {"prompt_tokens": 80, "completion_tokens": 25, "total_tokens": 105},
        }
        return ProviderCompletionResult(
            provider=self.name,
            model=model,
            response_json=resp,
            prompt_tokens=80,
            completion_tokens=25,
            total_tokens=105,
            provider_latency_ms=4.0,
            tool_calls_count=len(tool_calls),
            response_text=content or "",
        )

    async def chat_completion_stream(self, model: str, payload: dict) -> ProviderStreamSession:
        raise NotImplementedError


@pytest.fixture(autouse=True)
async def setup_m8():
    await init_db()
    await seed_mock_orders(reset=True)
    reset_provider_registry()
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


async def test_refund_agent_multihop_refund_escalation_pii_and_traces():
    settings = Settings(
        GROQ_API_KEY="",
        GEMINI_API_KEY="",
        OPENAI_API_KEY="",
        ANTHROPIC_API_KEY="",
        OPENROUTER_API_KEY="",
        ENABLE_MOCK_PROVIDER=True,
    )
    registry = reset_provider_registry(settings=settings)
    refund_spy = ScriptedRefundLLMAdapter(scenario="refund", name="mock")
    registry.register("mock", refund_spy)

    api_key = await ensure_refund_agent_bootstrap()
    gw_transport = ASGITransport(app=gateway_app)
    cp_transport = ASGITransport(app=control_plane_app)

    consumer = TraceConsumer(consumer_name=f"m8-worker-{uuid.uuid4().hex[:6]}")
    await consumer.ensure_group()
    await consumer.drain()

    async with (
        AsyncClient(transport=gw_transport, base_url="http://gw") as gw_client,
        AsyncClient(transport=cp_transport, base_url="http://cp") as cp_client,
    ):
        # 1. Eligible late VIP refund with PII in customer message
        agent = TomatoRefundAgent(gateway_url="http://gw", api_key=api_key, http_client=gw_client)
        res = await agent.resolve(
            user_message=(
                "Order ORD-1001 was 43 minutes late! Reach me on +91 9876543210 or "
                "aarav.sharma@example.in for my refund."
            ),
            provider="mock",
        )

        assert res.trace_id.startswith("tr_refund_")
        assert len(res.llm_hops) == 4
        assert [s["tool"] for s in res.tool_steps] == [
            "lookup_order",
            "get_customer_history",
            "check_refund_eligibility",
            "issue_refund",
        ]
        assert res.tool_steps[-1]["result"]["success"] is True
        assert res.tool_steps[-1]["result"]["amount_inr"] == 500.0
        assert "500" in res.reply

        # Verify PII was redacted BEFORE hitting the LLM provider
        first_hop_text = json.dumps(refund_spy.seen_messages[0])
        assert "9876543210" not in first_hop_text
        assert "aarav.sharma@example.in" not in first_hop_text
        assert "[REDACTED_PHONE]" in first_hop_text
        assert "[REDACTED_EMAIL]" in first_hop_text

        # Verify real refund persisted in mock_orders DB
        async with get_session_factory()() as session:
            refunds = (
                await session.execute(select(MockRefund).where(MockRefund.order_id == "ORD-1001"))
            ).scalars().all()
            assert len(refunds) == 1
            assert refunds[0].status == "approved"
            assert refunds[0].amount_inr == 500.0

        # 2. Abuse escalation scenario (ORD-1003)
        esc_spy = ScriptedRefundLLMAdapter(scenario="escalate", name="mock")
        registry.register("mock", esc_spy)
        res_esc = await agent.resolve(
            user_message="Refund my order ORD-1003 right now.",
            provider="mock",
        )
        assert [s["tool"] for s in res_esc.tool_steps] == [
            "check_refund_eligibility",
            "escalate_to_human",
        ]
        assert res_esc.tool_steps[0]["result"]["requires_escalation"] is True
        assert res_esc.tool_steps[1]["result"]["status"] == "escalated"

        # 3. Drain async trace pipeline and verify all 4 correlated hops appear in Observability!
        await flush_trace_publish_tasks()
        await consumer.drain()

        trace_resp = await cp_client.get(f"/api/traces/{res.trace_id}")
        assert trace_resp.status_code == 200
        trace_data = trace_resp.json()
        assert trace_data["span_count"] == 4
        assert all(s["prompt_name"] == "refund-agent-system" for s in trace_data["spans"])
        # Zero PII leaked in traces!
        for span in trace_data["spans"]:
            assert "9876543210" not in str(span["request_preview"])
            assert "aarav.sharma@example.in" not in str(span["request_preview"])


async def test_live_refund_agent_end_to_end_through_gateway():
    """
    Live M8 proof: runs the real TomatoRefundAgent against live Gemini through our Gateway
    with mock orders DB tools, PII redaction, and verified traces in Observability.
    """
    if "gemini" not in get_settings().configured_providers():
        pytest.skip("Gemini provider not configured")

    await seed_mock_orders(reset=True)
    api_key = await ensure_refund_agent_bootstrap()
    gw_transport = ASGITransport(app=gateway_app)
    cp_transport = ASGITransport(app=control_plane_app)

    consumer = TraceConsumer(consumer_name=f"m8-live-{uuid.uuid4().hex[:6]}")
    await consumer.ensure_group()
    await consumer.drain()

    async with (
        AsyncClient(transport=gw_transport, base_url="http://gw") as gw_client,
        AsyncClient(transport=cp_transport, base_url="http://cp") as cp_client,
    ):
        agent = TomatoRefundAgent(gateway_url="http://gw", api_key=api_key, http_client=gw_client)
        res = await agent.resolve(
            user_message=(
                "Hi, my order ORD-1004 had spilled sambar that ruined all the food. "
                "My phone is +91 9740055566. Please check eligibility and process my refund."
            ),
            provider="gemini",
        )
        print(
            f"[LIVE AGENT] trace_id={res.trace_id} hops={len(res.llm_hops)} "
            f"tools={[s['tool'] for s in res.tool_steps]} cost=₹{res.total_cost_inr:.6f}"
        )
        print(f"[LIVE AGENT REPLY] {res.reply}")

        assert len(res.llm_hops) >= 2
        tool_names = [s["tool"] for s in res.tool_steps]
        assert "lookup_order" in tool_names or "check_refund_eligibility" in tool_names
        assert "issue_refund" in tool_names
        assert res.reply

        # Verify refund actually recorded in Postgres mock_refunds
        async with get_session_factory()() as session:
            refunds = (
                await session.execute(select(MockRefund).where(MockRefund.order_id == "ORD-1004"))
            ).scalars().all()
            assert len(refunds) == 1
            assert refunds[0].status == "approved"
            assert refunds[0].amount_inr == 430.0

        # Verify traces drained and visible in Control Plane with zero raw PII
        await flush_trace_publish_tasks()
        await consumer.drain()

        trace_resp = await cp_client.get(f"/api/traces/{res.trace_id}")
        assert trace_resp.status_code == 200
        spans = trace_resp.json()["spans"]
        assert len(spans) == len(res.llm_hops)
        assert all(s["provider"] == "gemini" for s in spans)
        assert all("9740055566" not in str(s["request_preview"]) for s in spans)
