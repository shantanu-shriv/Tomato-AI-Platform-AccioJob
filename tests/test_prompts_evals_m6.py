import json
import time
import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from tomato_control_plane.main import app as control_plane_app
from tomato_eval_worker.runner import EvalRunner, GatewayEvalInvoker
from tomato_eval_worker.scorer import score_eval_output
from tomato_gateway.cache import clear_team_cache, flush_cache_background_tasks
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
from tomato_shared import close_db, close_redis, init_db
from tomato_shared.config import Settings
from tomato_shared.database import get_session_factory
from tomato_shared.models import EvalDataset, EvalRun, Team


class PromptAwareSpyAdapter(BaseProviderAdapter):
    """
    Simulates two models where Prompt v2 ("STRICT JSON") produces accurate JSON outputs
    while Prompt v1 produces vague prose, letting us assert 2x2 matrix winner selection.
    """

    def __init__(self, name: str, latency_ms: float = 10.0) -> None:
        super().__init__(client=get_http_client(), timeout_seconds=5.0)
        self.name = name
        self.latency_ms = latency_ms
        self.captured_messages: list[list[dict]] = []

    async def chat_completion(self, model: str, payload: dict) -> ProviderCompletionResult:
        messages = payload["messages"]
        self.captured_messages.append(messages)
        joined = " ".join(str(m.get("content") or "") for m in messages)

        if "STRICT JSON" in joined:
            if "late" in joined.lower():
                text = json.dumps({"action": "approve_refund", "priority": "high"})
            elif "missing" in joined.lower():
                text = json.dumps({"action": "partial_refund", "priority": "medium"})
            else:
                text = json.dumps({"action": "escalate", "priority": "low"})
        else:
            text = "We are sorry for the inconvenience, someone will look into this."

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
            "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
        }
        return ProviderCompletionResult(
            provider=self.name,
            model=model,
            response_json=resp,
            prompt_tokens=40,
            completion_tokens=20,
            total_tokens=60,
            provider_latency_ms=self.latency_ms,
            response_text=text,
        )

    async def chat_completion_stream(self, model: str, payload: dict) -> ProviderStreamSession:
        raise NotImplementedError


@pytest.fixture(autouse=True)
async def setup_m6():
    await init_db()
    settings = Settings(
        GROQ_API_KEY="dummy_groq",
        GEMINI_API_KEY="dummy_gemini",
        OPENAI_API_KEY="",
        ANTHROPIC_API_KEY="",
        OPENROUTER_API_KEY="",
        ENABLE_MOCK_PROVIDER=False,
    )
    registry = reset_provider_registry(settings=settings)
    registry.register("groq", PromptAwareSpyAdapter("groq", latency_ms=12.0))
    registry.register("gemini", PromptAwareSpyAdapter("gemini", latency_ms=25.0))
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


async def test_eval_scorer_modes():
    s_exact, p_exact = await score_eval_output(
        "APPROVED", {"match_mode": "exact", "expected_output": "approved"}
    )
    assert s_exact == 1.0 and p_exact is True

    s_json, p_json = await score_eval_output(
        '```json\n{"action": "approve_refund", "priority": "high"}\n```',
        {
            "match_mode": "json_fields",
            "expected_json_fields": {"action": "approve_refund", "priority": "high"},
        },
    )
    assert s_json == 1.0 and p_json is True

    s_sem, p_sem = await score_eval_output(
        "Paris is the capital of France.",
        {"match_mode": "semantic", "expected_output": "France's capital city is Paris."},
    )
    assert s_sem >= 0.85 and p_sem is True


async def test_prompt_registry_zero_deploy_promote_and_2x2_eval_run():
    prompt_name = f"refund-classifier-{uuid.uuid4().hex[:8]}"
    dataset_name = f"refund-eval-ds-{uuid.uuid4().hex[:8]}"

    gw_transport = ASGITransport(app=gateway_app)
    cp_transport = ASGITransport(app=control_plane_app)

    team_id: str | None = None
    dataset_id: str | None = None
    run_id: str | None = None

    async with (
        AsyncClient(transport=gw_transport, base_url="http://gw") as gw,
        AsyncClient(transport=cp_transport, base_url="http://cp") as cp,
    ):
        try:
            # 1. Create team for Gateway calls
            t_resp = await gw.post("/api/eval/team", json={"rpm": 200, "budget_inr": 500.0})
            api_key = t_resp.json()["api_key"]
            team_id = t_resp.json()["team_id"]

            # 2. Create Prompt v1 (auto-promoted to live)
            p1_resp = await cp.post(
                "/api/prompts",
                json={
                    "name": prompt_name,
                    "description": "Refund triage prompt",
                    "template": "Classify refund for {{customer_tier}} user on issue: {{issue}}.",
                    "auto_promote": True,
                },
            )
            assert p1_resp.status_code == 201
            p1 = p1_resp.json()
            assert p1["live_version"] == 1
            assert p1["versions"][0]["variables"] == ["customer_tier", "issue"]

            # 3. Call Gateway with X-Tomato-Prompt -> resolves v1 live!
            r_v1 = await gw.post(
                "/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "X-Tomato-Prompt": prompt_name,
                    "X-Tomato-Prompt-Vars": json.dumps(
                        {"customer_tier": "VIP", "issue": "late delivery"}
                    ),
                },
                json={"model": "auto", "messages": [{"role": "user", "content": "Help me"}]},
            )
            assert r_v1.status_code == 200
            assert r_v1.headers["x-tomato-prompt-name"] == prompt_name
            assert r_v1.headers["x-tomato-prompt-version"] == "1"
            assert "inconvenience" in r_v1.json()["choices"][0]["message"]["content"]

            # 4. Create Prompt v2 (NOT promoted yet) -> Gateway must still serve v1
            p2_resp = await cp.post(
                f"/api/prompts/{prompt_name}/versions",
                json={
                    "template": (
                        "STRICT JSON mode for {{customer_tier}} customer. "
                        "Evaluate issue '{{issue}}' and return action + priority JSON."
                    ),
                    "changelog": "Switch to strict JSON output",
                    "promote": False,
                },
            )
            assert p2_resp.status_code == 201
            assert p2_resp.json()["version"] == 2
            assert p2_resp.json()["is_live"] is False

            # Check diff endpoint between v1 and v2
            diff_resp = await cp.get(
                f"/api/prompts/{prompt_name}/diff?from_version=1&to_version=2"
            )
            assert diff_resp.status_code == 200
            assert "STRICT JSON" in diff_resp.json()["diff"]

            # 5. Create Eval Dataset (3 items)
            ds_resp = await cp.post(
                "/api/evals/datasets",
                json={
                    "name": dataset_name,
                    "description": "Tomato refund triage benchmark",
                    "items": [
                        {
                            "input_variables": {
                                "customer_tier": "VIP",
                                "issue": "Order arrived 45 mins late",
                            },
                            "user_message": "Please process my refund.",
                            "expected_output": "approve_refund",
                            "match_mode": "json_fields",
                            "expected_json_fields": {
                                "action": "approve_refund",
                                "priority": "high",
                            },
                        },
                        {
                            "input_variables": {
                                "customer_tier": "gold",
                                "issue": "Missing garlic naan item",
                            },
                            "user_message": "One item was missing.",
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
                                "issue": "General complaint",
                            },
                            "user_message": "I am unhappy.",
                            "expected_output": "escalate",
                            "match_mode": "json_fields",
                            "expected_json_fields": {
                                "action": "escalate",
                                "priority": "low",
                            },
                        },
                    ],
                },
            )
            assert ds_resp.status_code == 201
            dataset_id = ds_resp.json()["id"]

            # 6. Enqueue 2x2 Eval Run (v1 vs v2 across groq & gemini)
            runner = EvalRunner(
                consumer_name=f"test-eval-{uuid.uuid4().hex[:6]}",
                invoker=GatewayEvalInvoker(api_key=api_key, http_client=gw),
            )
            await runner.ensure_group()
            # Drain any stale queue items first
            await runner.consume_once(batch_size=20, block_ms=50)

            run_resp = await cp.post(
                "/api/evals/runs",
                json={
                    "name": "v1 vs v2 across groq and gemini",
                    "dataset_id": dataset_id,
                    "prompt_name": prompt_name,
                    "versions": [1, 2],
                    "models": [
                        {"provider": "groq", "model": "llama-3.1-8b-instant"},
                        {"provider": "gemini", "model": "gemini-3.5-flash-lite"},
                    ],
                },
            )
            assert run_resp.status_code == 202
            run_id = run_resp.json()["id"]
            assert run_resp.json()["status"] == "queued"

            # Execute background job from Redis Stream
            processed = await runner.consume_once(batch_size=5, block_ms=500)
            assert processed >= 1

            # Inspect completed 2x2 comparison matrix
            detail_resp = await cp.get(f"/api/evals/runs/{run_id}")
            assert detail_resp.status_code == 200
            detail = detail_resp.json()
            assert detail["status"] == "completed"
            assert len(detail["results"]) == 12  # 2 versions * 2 models * 3 items
            summary = detail["summary"]
            assert len(summary["variants"]) == 4

            v1_variants = [v for v in summary["variants"] if v["prompt_version"] == 1]
            v2_variants = [v for v in summary["variants"] if v["prompt_version"] == 2]
            assert all(v["avg_accuracy"] == 0.0 for v in v1_variants)
            assert all(v["avg_accuracy"] == 1.0 for v in v2_variants)
            assert all(v["avg_cost_inr"] > 0.0 for v in summary["variants"])
            assert all(v["p95_latency_ms"] >= v["p50_latency_ms"] for v in summary["variants"])

            # Winner must be prompt v2 on the cheaper model (groq llama-3.1-8b-instant)
            winner = summary["winner"]
            assert winner["prompt_version"] == 2
            assert winner["provider"] == "groq"
            assert winner["avg_accuracy"] == 1.0

            # 7. Promote winning v2 WITHOUT any deploy/restart!
            promo_resp = await cp.post(f"/api/prompts/{prompt_name}/promote", json={"version": 2})
            assert promo_resp.status_code == 200
            assert promo_resp.json()["live_version"] == 2

            # Very next Gateway call IMMEDIATELY uses v2!
            r_v2 = await gw.post(
                "/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "X-Tomato-Prompt": prompt_name,
                    "X-Tomato-Prompt-Vars": json.dumps(
                        {"customer_tier": "VIP", "issue": "late delivery"}
                    ),
                },
                json={"model": "auto", "messages": [{"role": "user", "content": "Help me"}]},
            )
            assert r_v2.status_code == 200
            assert r_v2.headers["x-tomato-prompt-version"] == "2"
            parsed_v2 = json.loads(r_v2.json()["choices"][0]["message"]["content"])
            assert parsed_v2["action"] == "approve_refund"
        finally:
            await flush_trace_publish_tasks()
            await flush_cache_background_tasks()
            await flush_usage_background_tasks()
            if team_id:
                await clear_team_cache(team_id)
            async with get_session_factory()() as session:
                if run_id:
                    run_obj = await session.get(EvalRun, run_id)
                    if run_obj:
                        await session.delete(run_obj)
                if dataset_id:
                    ds_obj = await session.get(EvalDataset, dataset_id)
                    if ds_obj:
                        await session.delete(ds_obj)
                if team_id:
                    team_obj = await session.get(Team, team_id)
                    if team_obj:
                        await session.delete(team_obj)
                await session.commit()
            await cp.delete(f"/api/prompts/{prompt_name}")


async def test_prompt_redis_hit_skips_postgres_session(monkeypatch):
    """Verify Gateway hot path skips Postgres session creation when prompt is warm in Redis."""
    from tomato_gateway.routers import chat as chat_router
    from tomato_shared.prompts import ResolvedPrompt, cache_live_prompt
    from tomato_shared.redis_client import get_redis

    prompt_name = f"hot-redis-prompt-{uuid.uuid4().hex[:8]}"
    team_id = None
    try:
        async with AsyncClient(transport=ASGITransport(app=gateway_app), base_url="http://gw") as gw:
            ev_team = await gw.post("/api/eval/team", json={"rpm": 60, "budget_inr": 50.0})
            api_key = ev_team.json()["api_key"]
            team_id = ev_team.json()["team_id"]

            await cache_live_prompt(
                get_redis(),
                ResolvedPrompt(
                    prompt_id="pid-hot-test",
                    name=prompt_name,
                    version=1,
                    template="STRICT JSON for {{issue}}",
                    variables=["issue"],
                    is_live=True,
                ),
            )

            def _forbid_db_session():
                raise AssertionError("Postgres session must not be opened on Redis prompt hit!")

            monkeypatch.setattr(chat_router, "get_session_factory", _forbid_db_session)

            # Both live lookup and pinned version lookup must succeed purely from Redis
            for extra in ({}, {"X-Tomato-Prompt-Version": "1"}):
                resp = await gw.post(
                    "/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "X-Tomato-Prompt": prompt_name,
                        "X-Tomato-Prompt-Vars": json.dumps({"issue": "late delivery"}),
                        "X-Tomato-Cache": "bypass",
                        **extra,
                    },
                    json={"model": "auto", "messages": [{"role": "user", "content": "Help"}]},
                )
                assert resp.status_code == 200
                assert resp.headers["x-tomato-prompt-version"] == "1"
    finally:
        await flush_trace_publish_tasks()
        await flush_cache_background_tasks()
        await flush_usage_background_tasks()
        if team_id:
            await clear_team_cache(team_id)
            async with get_session_factory()() as session:
                team_obj = await session.get(Team, team_id)
                if team_obj:
                    await session.delete(team_obj)
                await session.commit()
        await get_redis().delete(
            f"tomato:prompt:live:{prompt_name}",
            f"tomato:prompt:live:{prompt_name}:v1",
        )
