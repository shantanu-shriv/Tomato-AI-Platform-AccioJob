"""Idempotent demo data seeder for Tomato AI Platform."""

import asyncio

from sqlalchemy import select
from tomato_refund_agent.agent import ensure_refund_agent_bootstrap
from tomato_shared import close_db, close_redis, init_db
from tomato_shared.auth import build_auth_context, cache_key_context, generate_api_key
from tomato_shared.config import get_settings
from tomato_shared.database import get_session_factory
from tomato_shared.models import APIKey, EvalDataset, Prompt, PromptVersion, Team
from tomato_shared.prompts import ResolvedPrompt, cache_live_prompt, extract_template_variables
from tomato_shared.redis_client import get_redis


async def seed_all() -> None:
    await init_db()
    settings = get_settings()
    providers = settings.configured_providers()
    shadow_prov = "gemini" if "gemini" in providers else (providers[0] if providers else None)
    shadow_model = "gemini-3.5-flash-lite" if shadow_prov == "gemini" else None

    # 1. Bootstrap Refund Agent (mock orders DB, refund-agent-system v1/v2, refund-support team)
    refund_key = await ensure_refund_agent_bootstrap()
    print(f"[seed] Bootstrapped refund-support team & mock orders (key prefix: {refund_key[:12]}...)")

    async with get_session_factory()() as session:
        # 2. Seed additional product teams
        demo_teams = [
            {
                "name": "checkout-assistant",
                "routing_policy": "cheapest",
                "budget_inr": 1000.0,
                "blocked_topics": ["politics", "gambling", "competitor"],
                "cache_enabled": True,
                "cache_similarity_threshold": 0.92,
                "shadow_enabled": bool(shadow_prov and shadow_model),
                "shadow_sample_rate": 0.25 if (shadow_prov and shadow_model) else 0.0,
                "shadow_provider": shadow_prov,
                "shadow_model": shadow_model,
            },
            {
                "name": "search-ranking",
                "routing_policy": "fastest",
                "budget_inr": 2500.0,
                "blocked_topics": ["adult", "violence"],
                "cache_enabled": True,
                "cache_similarity_threshold": 0.90,
            },
            {
                "name": "vip-concierge",
                "routing_policy": "best_quality",
                "budget_inr": 5000.0,
                "blocked_topics": ["politics", "crypto"],
                "cache_enabled": True,
                "cache_similarity_threshold": 0.94,
            },
        ]

        for cfg in demo_teams:
            existing = (
                await session.execute(select(Team).where(Team.name == cfg["name"]))
            ).scalar_one_or_none()
            if existing is None:
                team = Team(**cfg)
                session.add(team)
                await session.flush()
                raw_key, prefix, key_hash = generate_api_key()
                key = APIKey(
                    team_id=team.id,
                    name="default",
                    key_prefix=prefix,
                    key_hash=key_hash,
                    rpm_limit=120,
                    is_active=True,
                )
                session.add(key)
                await session.flush()
                await cache_key_context(get_redis(), key_hash, build_auth_context(team, key))
                print(f"[seed] Created team '{team.name}' (key: {raw_key})")

        # 3. Seed order-triage prompt (v1 live + v2 ready for 2x2 eval comparison)
        triage_prompt = (
            await session.execute(select(Prompt).where(Prompt.name == "order-triage"))
        ).scalar_one_or_none()
        if triage_prompt is None:
            triage_prompt = Prompt(
                name="order-triage",
                description="Classifies Tomato delivery support tickets by urgency and action.",
                live_version=1,
            )
            session.add(triage_prompt)
            await session.flush()

            v1_tpl = (
                "You are Tomato support triage. Read the issue for a {{customer_tier}} customer: "
                "'{{issue}}'. Briefly recommend an action."
            )
            v2_tpl = (
                "You are Tomato's strict ticket triage classifier for {{customer_tier}} customers.\n"
                "Issue: {{issue}}\n"
                "Respond ONLY with a compact JSON object containing two keys:\n"
                '- "action": one of "approve_refund", "partial_refund", "escalate", or "track_order"\n'
                '- "priority": one of "high", "medium", or "low"\n'
                "No markdown fences or extra text."
            )
            pv1 = PromptVersion(
                prompt_id=triage_prompt.id,
                version=1,
                template=v1_tpl,
                variables=extract_template_variables(v1_tpl),
                changelog="Baseline free-text triage prompt",
            )
            pv2 = PromptVersion(
                prompt_id=triage_prompt.id,
                version=2,
                template=v2_tpl,
                variables=extract_template_variables(v2_tpl),
                changelog="Strict JSON action + priority output schema",
            )
            session.add_all([pv1, pv2])
            await session.flush()
            await cache_live_prompt(
                get_redis(),
                ResolvedPrompt(
                    prompt_id=triage_prompt.id,
                    name=triage_prompt.name,
                    version=1,
                    template=v1_tpl,
                    variables=list(pv1.variables or []),
                    is_live=True,
                ),
            )
            print("[seed] Created prompt 'order-triage' (v1 live, v2 candidate)")

        # 4. Seed eval dataset for Evals Lab
        ds_name = "tomato-order-triage-v1"
        existing_ds = (
            await session.execute(select(EvalDataset).where(EvalDataset.name == ds_name))
        ).scalar_one_or_none()
        if existing_ds is None:
            ds = EvalDataset(
                name=ds_name,
                description="4-case Tomato delivery support triage dataset for v1 vs v2 evals.",
                items=[
                    {
                        "input_variables": {
                            "customer_tier": "VIP",
                            "issue": "Biryani order arrived 45 minutes late and completely cold.",
                        },
                        "user_message": "Classify this support ticket.",
                        "expected_output": "approve_refund",
                        "match_mode": "json_fields",
                        "expected_json_fields": {"action": "approve_refund", "priority": "high"},
                    },
                    {
                        "input_variables": {
                            "customer_tier": "gold",
                            "issue": "Peri-peri fries were missing from my burger bag.",
                        },
                        "user_message": "Classify this support ticket.",
                        "expected_output": "partial_refund",
                        "match_mode": "json_fields",
                        "expected_json_fields": {
                            "action": "partial_refund",
                            "priority": "medium",
                        },
                    },
                    {
                        "input_variables": {
                            "customer_tier": "standard",
                            "issue": "Customer has 6 refunds on 8 orders and claims food tasted off despite sealed photo.",
                        },
                        "user_message": "Classify this support ticket.",
                        "expected_output": "escalate",
                        "match_mode": "json_fields",
                        "expected_json_fields": {"action": "escalate"},
                    },
                    {
                        "input_variables": {
                            "customer_tier": "standard",
                            "issue": "Order is currently in transit and rider is 10 minutes away.",
                        },
                        "user_message": "Classify this support ticket.",
                        "expected_output": "track_order",
                        "match_mode": "json_fields",
                        "expected_json_fields": {"action": "track_order", "priority": "low"},
                    },
                ],
            )
            session.add(ds)
            print(f"[seed] Created eval dataset '{ds_name}' (4 items)")

        await session.commit()

    await close_redis()
    await close_db()
    print("[seed] Done.")


if __name__ == "__main__":
    asyncio.run(seed_all())
