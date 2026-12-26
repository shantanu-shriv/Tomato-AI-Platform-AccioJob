from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import APIError
from pydantic import BaseModel, Field
from tomato_shared import close_db, close_redis, init_db

from tomato_refund_agent.agent import TomatoRefundAgent, ensure_refund_agent_bootstrap
from tomato_refund_agent.orders_db import list_mock_orders_snapshot, seed_mock_orders

_runtime_agent: TomatoRefundAgent | None = None

DEMO_SCENARIOS = [
    {
        "id": "late_vip_pii",
        "title": "Late VIP Delivery + PII Redaction (ORD-1001)",
        "order_id": "ORD-1001",
        "message": (
            "Hi! My biryani order ORD-1001 arrived 43 minutes late and cold. "
            "Please call me at +91 9876543210 or email aarav.sharma@example.in "
            "and issue a refund."
        ),
    },
    {
        "id": "missing_item",
        "title": "Missing Peri-Peri Fries (ORD-1002)",
        "order_id": "ORD-1002",
        "message": (
            "My order ORD-1002 from Truffles Burgers was missing the Peri-Peri Fries. "
            "Can I get a refund for the missing item?"
        ),
    },
    {
        "id": "abuse_escalation",
        "title": "Repeat Refund Abuse -> Escalation (ORD-1003)",
        "order_id": "ORD-1003",
        "message": (
            "I want a full refund for order ORD-1003, the mutton ghee roast didn't taste great."
        ),
    },
    {
        "id": "spoiled_food",
        "title": "Spoiled / Spilled Sambar (ORD-1004)",
        "order_id": "ORD-1004",
        "message": (
            "The sambar spilled all over my idli and dosa in order ORD-1004 and ruined the meal. "
            "Please help with a refund."
        ),
    },
    {
        "id": "in_transit",
        "title": "Order Still In Transit (ORD-1005)",
        "order_id": "ORD-1005",
        "message": "Where is my order ORD-1005? I want a refund right now.",
    },
]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _runtime_agent
    await init_db()
    api_key = await ensure_refund_agent_bootstrap()
    _runtime_agent = TomatoRefundAgent(api_key=api_key)
    yield
    if _runtime_agent is not None:
        await _runtime_agent.aclose()
    await close_redis()
    await close_db()


app = FastAPI(title="Tomato Refund-Resolution Agent", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RefundChatRequest(BaseModel):
    message: str = Field(min_length=1)
    model: str = "auto"
    policy: Literal["cheapest", "fastest", "best_quality"] | None = None
    provider: str | None = None
    chaos_header: str | None = None


@app.get("/health")
async def health():
    return {"status": "ok", "service": "refund-agent"}


@app.get("/scenarios")
async def list_scenarios():
    return {"scenarios": DEMO_SCENARIOS}


@app.get("/orders")
async def get_orders():
    await seed_mock_orders(reset=False)
    return await list_mock_orders_snapshot()


@app.post("/orders/reset")
async def reset_orders():
    await seed_mock_orders(reset=True)
    return {"status": "reset", **(await list_mock_orders_snapshot())}


@app.post("/chat")
async def refund_chat(payload: RefundChatRequest):
    global _runtime_agent
    if _runtime_agent is None:
        api_key = await ensure_refund_agent_bootstrap()
        _runtime_agent = TomatoRefundAgent(api_key=api_key)

    try:
        result = await _runtime_agent.resolve(
            user_message=payload.message,
            model=payload.model,
            policy=payload.policy,
            provider=payload.provider,
            chaos_header=payload.chaos_header,
        )
    except APIError as exc:
        raise HTTPException(
            status_code=getattr(exc, "status_code", 502) or 502,
            detail=str(exc),
        ) from exc

    return {
        "trace_id": result.trace_id,
        "reply": result.reply,
        "tool_steps": result.tool_steps,
        "llm_hops": result.llm_hops,
        "total_cost_inr": result.total_cost_inr,
        "total_latency_ms": result.total_latency_ms,
    }
