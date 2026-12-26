import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx
from openai import AsyncOpenAI
from sqlalchemy import select
from tomato_shared.auth import build_auth_context, cache_key_context, generate_api_key
from tomato_shared.config import get_settings
from tomato_shared.database import get_session_factory
from tomato_shared.models import APIKey, Prompt, PromptVersion, Team
from tomato_shared.prompts import ResolvedPrompt, cache_live_prompt, extract_template_variables
from tomato_shared.redis_client import get_redis

from tomato_refund_agent.orders_db import (
    REFUND_AGENT_TOOLS,
    execute_tool,
    parse_tool_arguments,
    seed_mock_orders,
)

logger = logging.getLogger("tomato.refund_agent")

REFUND_PROMPT_NAME = "refund-agent-system"
REFUND_PROMPT_V1 = (
    "You are Tomato's helpful food-delivery refund support agent. "
    "Always use tools to inspect the order (`lookup_order`), customer history (`get_customer_history`), "
    "and refund eligibility (`check_refund_eligibility`) before deciding. "
    "If eligible, call `issue_refund` with the recommended INR amount. "
    "If `requires_escalation` is true, call `escalate_to_human` and do NOT issue a refund. "
    "Never repeat sensitive personal information (phone, email, Aadhaar, PAN). "
    "Keep your final reply polite, concise, and include exact order/refund/ticket IDs and INR amounts."
)
REFUND_PROMPT_V2 = (
    "You are Tomato's Senior Refund Resolution Specialist (v2 — concise & empathetic). "
    "Follow this exact workflow for {{brand}} support:\n"
    "1. Call `lookup_order` to verify order status, items, and delivery SLA.\n"
    "2. Call `get_customer_history` and `check_refund_eligibility` to verify policy & trust score.\n"
    "3. If eligible=true, immediately call `issue_refund` for the exact recommended INR amount.\n"
    "4. If requires_escalation=true, immediately call `escalate_to_human` (never auto-refund).\n"
    "5. Reply warmly in 2-3 sentences with the exact Order ID, Action Taken (Refund ID or Ticket ID), "
    "and INR amount (if applicable). Never expose phone numbers, emails, Aadhaar, or PAN."
)


@dataclass
class AgentRunResult:
    trace_id: str
    reply: str
    tool_steps: list[dict[str, Any]] = field(default_factory=list)
    llm_hops: list[dict[str, Any]] = field(default_factory=list)
    total_cost_inr: float = 0.0
    total_latency_ms: float = 0.0


async def ensure_refund_agent_bootstrap() -> str:
    """
    Idempotently bootstrap:
    1. Seeded mock Tomato orders DB
    2. Prompt Registry `refund-agent-system` (v1 live, v2 ready to promote)
    3. Dedicated `refund-support` team & API key for Gateway traffic
    Returns a valid Gateway API key for the refund-support team.
    """
    await seed_mock_orders(reset=False)

    async with get_session_factory()() as session:
        # 1. Seed Prompt Registry v1 & v2 if missing
        prompt = (
            await session.execute(select(Prompt).where(Prompt.name == REFUND_PROMPT_NAME))
        ).scalar_one_or_none()
        if prompt is None:
            prompt = Prompt(
                name=REFUND_PROMPT_NAME,
                description="System prompt for Tomato Refund-Resolution Reference Agent (M8).",
                live_version=1,
            )
            session.add(prompt)
            await session.flush()

            pv1 = PromptVersion(
                prompt_id=prompt.id,
                version=1,
                template=REFUND_PROMPT_V1,
                variables=extract_template_variables(REFUND_PROMPT_V1),
                changelog="Initial refund resolution workflow",
            )
            pv2 = PromptVersion(
                prompt_id=prompt.id,
                version=2,
                template=REFUND_PROMPT_V2,
                variables=extract_template_variables(REFUND_PROMPT_V2),
                changelog="Structured 5-step empathetic specialist workflow with {{brand}} variable",
            )
            session.add_all([pv1, pv2])
            await session.flush()
            await cache_live_prompt(
                get_redis(),
                ResolvedPrompt(
                    prompt_id=prompt.id,
                    name=prompt.name,
                    version=1,
                    template=pv1.template,
                    variables=list(pv1.variables or []),
                    is_live=True,
                ),
            )

        # 2. Ensure `refund-support` team exists with an active key
        team = (
            await session.execute(select(Team).where(Team.name == "refund-support"))
        ).scalar_one_or_none()
        if team is None:
            team = Team(
                name="refund-support",
                routing_policy="cheapest",
                budget_inr=5000.0,
                token_budget=50_000_000,
                blocked_topics=["politics", "competitor"],
                cache_enabled=True,
            )
            session.add(team)
            await session.flush()

        raw_key, key_prefix, key_hash = generate_api_key()
        api_key = APIKey(
            team_id=team.id,
            name="refund-agent-runtime",
            key_prefix=key_prefix,
            key_hash=key_hash,
            rpm_limit=300,
            is_active=True,
        )
        session.add(api_key)
        await session.commit()
        await session.refresh(team)
        await session.refresh(api_key)
        await cache_key_context(get_redis(), key_hash, build_auth_context(team, api_key))
        return raw_key


class TomatoRefundAgent:
    """
    Reference App (M8): Refund-resolution agent that communicates with LLMs
    EXCLUSIVELY through Tomato's OpenAI-compatible Gateway using the official openai SDK.
    """

    def __init__(
        self,
        gateway_url: str | None = None,
        api_key: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        settings = get_settings()
        self.gateway_url = (gateway_url or settings.gateway_url).rstrip("/")
        self.api_key = api_key
        self._owns_http_client = http_client is None
        self._http_client = http_client
        self._sdk: AsyncOpenAI | None = None

    async def _get_api_key(self) -> str:
        if not self.api_key:
            self.api_key = await ensure_refund_agent_bootstrap()
        return self.api_key

    async def _get_sdk(self) -> AsyncOpenAI:
        if self._sdk is not None:
            return self._sdk
        api_key = await self._get_api_key()
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=60.0,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
        self._sdk = AsyncOpenAI(
            api_key=api_key,
            base_url=f"{self.gateway_url}/v1",
            max_retries=0,
            http_client=self._http_client,
        )
        return self._sdk

    async def aclose(self) -> None:
        self._sdk = None
        if self._owns_http_client and self._http_client is not None:
            if not self._http_client.is_closed:
                await self._http_client.aclose()
            self._http_client = None

    async def resolve(
        self,
        user_message: str,
        model: str = "auto",
        policy: str | None = None,
        provider: str | None = None,
        chaos_header: str | None = None,
        max_turns: int = 6,
    ) -> AgentRunResult:
        t0 = time.perf_counter()
        trace_id = f"tr_refund_{uuid.uuid4().hex[:12]}"
        sdk = await self._get_sdk()

        extra_headers: dict[str, str] = {
            "X-Tomato-Trace-Id": trace_id,
            "X-Tomato-Prompt": REFUND_PROMPT_NAME,
            "X-Tomato-Prompt-Vars": json.dumps({"brand": "Tomato"}),
        }
        if policy:
            extra_headers["X-Tomato-Policy"] = policy
        if provider:
            extra_headers["X-Tomato-Provider"] = provider
        if chaos_header:
            extra_headers["X-Tomato-Chaos"] = chaos_header

        messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]
        tool_steps: list[dict[str, Any]] = []
        llm_hops: list[dict[str, Any]] = []
        total_cost = 0.0
        final_reply = ""

        for hop in range(1, max_turns + 1):
            hop_start = time.perf_counter()
            raw_resp = await sdk.chat.completions.with_raw_response.create(
                model=model,
                messages=messages,
                tools=REFUND_AGENT_TOOLS,
                tool_choice="auto",
                temperature=0.0,
                max_tokens=512,
                extra_headers=extra_headers,
            )
            hop_ms = round((time.perf_counter() - hop_start) * 1000.0, 2)
            resp_headers = raw_resp.headers
            completion = raw_resp.parse()

            hop_cost = float(resp_headers.get("x-tomato-cost-inr", "0") or 0.0)
            total_cost = round(total_cost + hop_cost, 6)
            llm_hops.append(
                {
                    "hop": hop,
                    "request_id": resp_headers.get("x-tomato-request-id"),
                    "provider": resp_headers.get("x-tomato-provider"),
                    "model": resp_headers.get("x-tomato-model"),
                    "prompt_version": resp_headers.get("x-tomato-prompt-version"),
                    "fallback_used": resp_headers.get("x-tomato-fallback-used") == "true",
                    "pii_redacted": resp_headers.get("x-tomato-pii-redacted"),
                    "cost_inr": hop_cost,
                    "latency_ms": hop_ms,
                }
            )

            choice = completion.choices[0]
            msg = choice.message
            tool_calls = msg.tool_calls or []

            if not tool_calls:
                final_reply = (msg.content or "").strip()
                break

            # Append assistant tool-call turn and execute each requested tool
            assistant_dict: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
            messages.append(assistant_dict)

            for tc in tool_calls:
                args = parse_tool_arguments(tc.function.arguments)
                tool_result = await execute_tool(tc.function.name, args)
                tool_steps.append(
                    {
                        "hop": hop,
                        "tool": tc.function.name,
                        "arguments": args,
                        "result": tool_result,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )

        if not final_reply:
            final_reply = (
                "I have reviewed your order and recorded the necessary actions. "
                "Please let me know if you need anything else."
            )

        return AgentRunResult(
            trace_id=trace_id,
            reply=final_reply,
            tool_steps=tool_steps,
            llm_hops=llm_hops,
            total_cost_inr=total_cost,
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
