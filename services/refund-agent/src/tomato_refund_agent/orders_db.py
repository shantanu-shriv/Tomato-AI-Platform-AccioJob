import json
import uuid
from datetime import timedelta
from typing import Any

from sqlalchemy import delete, select
from tomato_shared.database import get_session_factory
from tomato_shared.models import MockCustomer, MockOrder, MockRefund, utcnow

SEED_CUSTOMERS = [
    {
        "customer_id": "CUST-101",
        "name": "Aarav Sharma",
        "email": "aarav.sharma@example.in",
        "phone": "+91 9876543210",
        "tier": "vip",
        "total_orders": 42,
        "past_refund_count": 1,
        "trust_score": 0.96,
    },
    {
        "customer_id": "CUST-102",
        "name": "Priya Nair",
        "email": "priya.nair@example.in",
        "phone": "+91 9811122233",
        "tier": "gold",
        "total_orders": 19,
        "past_refund_count": 0,
        "trust_score": 0.92,
    },
    {
        "customer_id": "CUST-103",
        "name": "Vikram Joshi",
        "email": "vikram.joshi@example.in",
        "phone": "+91 9900112233",
        "tier": "standard",
        "total_orders": 8,
        "past_refund_count": 6,
        "trust_score": 0.35,
    },
    {
        "customer_id": "CUST-104",
        "name": "Ananya Iyer",
        "email": "ananya.iyer@example.in",
        "phone": "+91 9740055566",
        "tier": "gold",
        "total_orders": 25,
        "past_refund_count": 1,
        "trust_score": 0.91,
    },
    {
        "customer_id": "CUST-105",
        "name": "Rohan Verma",
        "email": "rohan.verma@example.in",
        "phone": "+91 9650077788",
        "tier": "standard",
        "total_orders": 10,
        "past_refund_count": 0,
        "trust_score": 0.85,
    },
]

SEED_ORDERS = [
    {
        "order_id": "ORD-1001",
        "customer_id": "CUST-101",
        "restaurant_name": "Biryani Blues, Koramangala",
        "items": [
            {"name": "Hyderabadi Chicken Biryani", "qty": 1, "price_inr": 380.0},
            {"name": "Mirchi Ka Salan", "qty": 1, "price_inr": 120.0},
        ],
        "total_inr": 500.0,
        "status": "delivered",
        "promised_delivery_mins": 35,
        "actual_delivery_mins": 78,
        "delivery_notes": "Delayed 43 minutes due to heavy rain and rider reassignment.",
    },
    {
        "order_id": "ORD-1002",
        "customer_id": "CUST-102",
        "restaurant_name": "Truffles Burgers, Indiranagar",
        "items": [
            {"name": "All-American Cheeseburger", "qty": 1, "price_inr": 320.0},
            {"name": "Peri-Peri Fries", "qty": 1, "price_inr": 160.0},
            {"name": "Oreo Shake", "qty": 1, "price_inr": 190.0},
        ],
        "total_inr": 670.0,
        "status": "delivered",
        "promised_delivery_mins": 35,
        "actual_delivery_mins": 30,
        "delivery_notes": "Bag seal torn; rider noted Peri-Peri Fries might be missing.",
    },
    {
        "order_id": "ORD-1003",
        "customer_id": "CUST-103",
        "restaurant_name": "Empire Restaurant, Church Street",
        "items": [
            {"name": "Mutton Ghee Roast", "qty": 1, "price_inr": 490.0},
            {"name": "Kerala Parotta", "qty": 3, "price_inr": 150.0},
        ],
        "total_inr": 640.0,
        "status": "delivered",
        "promised_delivery_mins": 35,
        "actual_delivery_mins": 28,
        "delivery_notes": "Delivered on time with intact tamper-evident seal and photo proof.",
    },
    {
        "order_id": "ORD-1004",
        "customer_id": "CUST-104",
        "restaurant_name": "Rameshwaram Cafe, JP Nagar",
        "items": [
            {"name": "Ghee Podi Idli", "qty": 1, "price_inr": 180.0},
            {"name": "Masala Dosa", "qty": 1, "price_inr": 160.0},
            {"name": "Filter Coffee", "qty": 1, "price_inr": 90.0},
        ],
        "total_inr": 430.0,
        "status": "delivered",
        "promised_delivery_mins": 30,
        "actual_delivery_mins": 34,
        "delivery_notes": "Sambar container burst inside bag; food spoiled in transit.",
    },
    {
        "order_id": "ORD-1005",
        "customer_id": "CUST-105",
        "restaurant_name": "Meghana Foods, Residency Road",
        "items": [
            {"name": "Paneer Tikka Biryani", "qty": 1, "price_inr": 340.0},
            {"name": "Gulab Jamun", "qty": 1, "price_inr": 110.0},
        ],
        "total_inr": 450.0,
        "status": "in_transit",
        "promised_delivery_mins": 40,
        "actual_delivery_mins": 22,
        "delivery_notes": "Rider is 1.2 km away, ETA 10 minutes.",
    },
]


async def seed_mock_orders(reset: bool = False) -> None:
    """Idempotently seed Tomato mock customers and orders in Postgres."""
    async with get_session_factory()() as session:
        if reset:
            await session.execute(delete(MockRefund))
            await session.execute(delete(MockOrder))
            await session.execute(delete(MockCustomer))
            await session.commit()

        for c in SEED_CUSTOMERS:
            existing = await session.get(MockCustomer, c["customer_id"])
            if existing is None:
                session.add(MockCustomer(**c))
        await session.flush()

        now = utcnow()
        for idx, o in enumerate(SEED_ORDERS):
            existing = await session.get(MockOrder, o["order_id"])
            if existing is None:
                session.add(MockOrder(**o, ordered_at=now - timedelta(hours=idx + 1)))

        await session.commit()


async def list_mock_orders_snapshot() -> dict[str, Any]:
    async with get_session_factory()() as session:
        customers = (await session.execute(select(MockCustomer))).scalars().all()
        orders = (await session.execute(select(MockOrder))).scalars().all()
        refunds = (await session.execute(select(MockRefund))).scalars().all()

    cust_map = {c.customer_id: c for c in customers}
    refunds_by_order: dict[str, list[dict[str, Any]]] = {}
    for r in refunds:
        refunds_by_order.setdefault(r.order_id, []).append(
            {
                "refund_id": r.refund_id,
                "amount_inr": r.amount_inr,
                "reason": r.reason,
                "status": r.status,
                "created_at": r.created_at.isoformat(),
            }
        )

    return {
        "orders": [
            {
                "order_id": o.order_id,
                "customer_id": o.customer_id,
                "customer_name": cust_map[o.customer_id].name if o.customer_id in cust_map else "",
                "customer_tier": cust_map[o.customer_id].tier if o.customer_id in cust_map else "",
                "trust_score": (
                    cust_map[o.customer_id].trust_score if o.customer_id in cust_map else 0.0
                ),
                "past_refund_count": (
                    cust_map[o.customer_id].past_refund_count if o.customer_id in cust_map else 0
                ),
                "restaurant_name": o.restaurant_name,
                "items": o.items,
                "total_inr": o.total_inr,
                "status": o.status,
                "promised_delivery_mins": o.promised_delivery_mins,
                "actual_delivery_mins": o.actual_delivery_mins,
                "delay_mins": max(0, o.actual_delivery_mins - o.promised_delivery_mins),
                "delivery_notes": o.delivery_notes,
                "refunds": refunds_by_order.get(o.order_id, []),
            }
            for o in sorted(orders, key=lambda x: x.order_id)
        ]
    }


# ==========================================
# OpenAI Function Tool Definitions
# ==========================================

REFUND_AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": (
                "Look up a Tomato food order by order_id to inspect items, prices in INR, "
                "delivery status, promised vs actual delivery time, notes, and existing refunds."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Tomato order ID, e.g. ORD-1001",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer_history",
            "description": (
                "Fetch a customer's loyalty tier, total orders, past refund count, and trust score "
                "(PII-free) to check for refund abuse."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "Customer ID, e.g. CUST-101",
                    }
                },
                "required": ["customer_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": (
                "Evaluate Tomato's deterministic refund policy for an order and issue type. "
                "Returns eligibility, recommended refund amount in INR, or whether escalation is required."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order ID, e.g. ORD-1001"},
                    "issue_type": {
                        "type": "string",
                        "enum": [
                            "late_delivery",
                            "missing_item",
                            "spoiled_or_damaged",
                            "wrong_item",
                            "other",
                        ],
                        "description": "Categorized customer complaint type.",
                    },
                    "missing_item_name": {
                        "type": "string",
                        "description": "Optional name of missing item when issue_type is missing_item.",
                    },
                },
                "required": ["order_id", "issue_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": (
                "Approve and issue a refund in INR for an eligible order. "
                "Only call this after check_refund_eligibility confirms eligible=true."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount_inr": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "amount_inr", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": (
                "Escalate a suspicious, high-risk, or policy-exception order to a human support specialist."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "summary": {"type": "string"},
                },
                "required": ["order_id", "summary"],
            },
        },
    },
]


# ==========================================
# Tool Implementations
# ==========================================


async def execute_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if tool_name == "lookup_order":
        return await _tool_lookup_order(str(arguments.get("order_id", "")).strip().upper())
    if tool_name == "get_customer_history":
        return await _tool_get_customer_history(
            str(arguments.get("customer_id", "")).strip().upper()
        )
    if tool_name == "check_refund_eligibility":
        return await _tool_check_refund_eligibility(
            order_id=str(arguments.get("order_id", "")).strip().upper(),
            issue_type=str(arguments.get("issue_type", "other")).strip().lower(),
            missing_item_name=arguments.get("missing_item_name"),
        )
    if tool_name == "issue_refund":
        return await _tool_issue_refund(
            order_id=str(arguments.get("order_id", "")).strip().upper(),
            amount_inr=float(arguments.get("amount_inr", 0.0)),
            reason=str(arguments.get("reason", "Approved refund")),
        )
    if tool_name == "escalate_to_human":
        return await _tool_escalate_to_human(
            order_id=str(arguments.get("order_id", "")).strip().upper(),
            summary=str(arguments.get("summary", "Escalated for manual review")),
        )
    return {"error": f"Unknown tool '{tool_name}'"}


async def _tool_lookup_order(order_id: str) -> dict[str, Any]:
    async with get_session_factory()() as session:
        order = await session.get(MockOrder, order_id)
        if order is None:
            return {"found": False, "error": f"Order '{order_id}' not found."}
        refunds = (
            await session.execute(select(MockRefund).where(MockRefund.order_id == order_id))
        ).scalars().all()
    return {
        "found": True,
        "order_id": order.order_id,
        "customer_id": order.customer_id,
        "restaurant_name": order.restaurant_name,
        "items": order.items,
        "total_inr": order.total_inr,
        "status": order.status,
        "promised_delivery_mins": order.promised_delivery_mins,
        "actual_delivery_mins": order.actual_delivery_mins,
        "delay_mins": max(0, order.actual_delivery_mins - order.promised_delivery_mins),
        "delivery_notes": order.delivery_notes,
        "existing_refunds": [
            {"refund_id": r.refund_id, "amount_inr": r.amount_inr, "status": r.status}
            for r in refunds
        ],
    }


async def _tool_get_customer_history(customer_id: str) -> dict[str, Any]:
    async with get_session_factory()() as session:
        cust = await session.get(MockCustomer, customer_id)
        if cust is None:
            return {"found": False, "error": f"Customer '{customer_id}' not found."}
    refund_rate = round(cust.past_refund_count / max(cust.total_orders, 1), 2)
    return {
        "found": True,
        "customer_id": cust.customer_id,
        "tier": cust.tier,
        "total_orders": cust.total_orders,
        "past_refund_count": cust.past_refund_count,
        "refund_rate": refund_rate,
        "trust_score": cust.trust_score,
        "high_risk_flag": cust.trust_score < 0.5 or refund_rate >= 0.5,
    }


async def _tool_check_refund_eligibility(
    order_id: str,
    issue_type: str,
    missing_item_name: str | None = None,
) -> dict[str, Any]:
    async with get_session_factory()() as session:
        order = await session.get(MockOrder, order_id)
        if order is None:
            return {"eligible": False, "reason": f"Order '{order_id}' not found."}
        cust = await session.get(MockCustomer, order.customer_id)
        existing_refunds = (
            await session.execute(
                select(MockRefund).where(
                    MockRefund.order_id == order_id,
                    MockRefund.status == "approved",
                )
            )
        ).scalars().all()

    if existing_refunds:
        return {
            "eligible": False,
            "requires_escalation": False,
            "recommended_amount_inr": 0.0,
            "reason": f"Order {order_id} already has an approved refund ({existing_refunds[0].refund_id}).",
        }

    if order.status != "delivered":
        return {
            "eligible": False,
            "requires_escalation": False,
            "recommended_amount_inr": 0.0,
            "reason": (
                f"Order {order_id} is currently '{order.status}'. "
                "Refunds cannot be issued until delivery completes or order is cancelled."
            ),
        }

    if cust and (cust.trust_score < 0.5 or cust.past_refund_count >= 5):
        return {
            "eligible": False,
            "requires_escalation": True,
            "recommended_amount_inr": 0.0,
            "reason": (
                f"Customer {cust.customer_id} has high refund frequency "
                f"({cust.past_refund_count}/{cust.total_orders} orders, trust_score={cust.trust_score}). "
                "Must escalate to human specialist instead of auto-refunding."
            ),
        }

    delay_mins = max(0, order.actual_delivery_mins - order.promised_delivery_mins)
    tier = cust.tier if cust else "standard"

    if issue_type == "late_delivery":
        if delay_mins >= 30:
            pct = 1.0 if tier == "vip" else 0.5
            amt = round(order.total_inr * pct, 2)
            return {
                "eligible": True,
                "requires_escalation": False,
                "recommended_amount_inr": amt,
                "reason": (
                    f"Order delayed by {delay_mins} mins (>=30 min SLA breach). "
                    f"Tier '{tier}' qualifies for {int(pct * 100)}% refund (₹{amt})."
                ),
            }
        return {
            "eligible": False,
            "requires_escalation": False,
            "recommended_amount_inr": 0.0,
            "reason": f"Delivery delay was {delay_mins} mins (under 30-min refund SLA threshold).",
        }

    if issue_type == "spoiled_or_damaged":
        return {
            "eligible": True,
            "requires_escalation": False,
            "recommended_amount_inr": order.total_inr,
            "reason": f"Spoiled/damaged food qualifies for 100% refund (₹{order.total_inr}).",
        }

    if issue_type == "missing_item":
        matched_price = 0.0
        if missing_item_name:
            needle = missing_item_name.lower()
            for item in order.items:
                if needle in str(item.get("name", "")).lower():
                    matched_price = float(item.get("price_inr", 0.0)) * int(item.get("qty", 1))
                    break
        if matched_price <= 0.0 and order.items:
            matched_price = round(order.total_inr * 0.3, 2)
        return {
            "eligible": True,
            "requires_escalation": False,
            "recommended_amount_inr": round(matched_price, 2),
            "reason": f"Missing item verified; eligible for partial refund of ₹{matched_price:.2f}.",
        }

    return {
        "eligible": False,
        "requires_escalation": True,
        "recommended_amount_inr": 0.0,
        "reason": f"Issue type '{issue_type}' requires human review.",
    }


async def _tool_issue_refund(order_id: str, amount_inr: float, reason: str) -> dict[str, Any]:
    async with get_session_factory()() as session:
        order = await session.get(MockOrder, order_id)
        if order is None:
            return {"success": False, "error": f"Order '{order_id}' not found."}

        existing = (
            await session.execute(
                select(MockRefund).where(
                    MockRefund.order_id == order_id,
                    MockRefund.status == "approved",
                )
            )
        ).scalar_one_or_none()
        if existing is not None:
            return {
                "success": False,
                "error": f"Refund already approved for {order_id} ({existing.refund_id}).",
            }

        capped_amt = round(min(max(amount_inr, 0.0), order.total_inr), 2)
        refund_id = f"REF-{uuid.uuid4().hex[:8].upper()}"
        refund = MockRefund(
            refund_id=refund_id,
            order_id=order.order_id,
            customer_id=order.customer_id,
            amount_inr=capped_amt,
            reason=reason[:500],
            status="approved",
        )
        session.add(refund)

        cust = await session.get(MockCustomer, order.customer_id)
        if cust is not None:
            cust.past_refund_count += 1

        await session.commit()

    return {
        "success": True,
        "refund_id": refund_id,
        "order_id": order_id,
        "amount_inr": capped_amt,
        "status": "approved",
        "message": f"Refund {refund_id} of ₹{capped_amt:.2f} issued for {order_id}.",
    }


async def _tool_escalate_to_human(order_id: str, summary: str) -> dict[str, Any]:
    async with get_session_factory()() as session:
        order = await session.get(MockOrder, order_id)
        customer_id = order.customer_id if order else "UNKNOWN"
        ticket_id = f"ESC-{uuid.uuid4().hex[:8].upper()}"
        if order is not None:
            session.add(
                MockRefund(
                    refund_id=ticket_id,
                    order_id=order.order_id,
                    customer_id=customer_id,
                    amount_inr=0.0,
                    reason=summary[:500],
                    status="escalated",
                )
            )
            await session.commit()

    return {
        "success": True,
        "ticket_id": ticket_id,
        "order_id": order_id,
        "status": "escalated",
        "message": f"Escalation ticket {ticket_id} created for human review.",
    }


def parse_tool_arguments(raw_args: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if not raw_args:
        return {}
    try:
        parsed = json.loads(raw_args)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}
