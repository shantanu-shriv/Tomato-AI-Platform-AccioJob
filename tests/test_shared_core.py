import pytest
from tomato_shared.config import Settings
from tomato_shared.pricing import (
    calculate_cost_inr,
    find_model_spec,
    rank_models_for_policy,
)
from tomato_shared.schemas import (
    ChatCompletionRequest,
    EvalTeamCreateRequest,
    KeyAuthContext,
)


def test_configured_providers():
    s = Settings(
        GROQ_API_KEY="gsk_test",
        GEMINI_API_KEY="AIza_test",
        OPENAI_API_KEY="",
        ANTHROPIC_API_KEY="",
        OPENROUTER_API_KEY="",
        ENABLE_MOCK_PROVIDER=False,
    )
    assert s.configured_providers() == ["groq", "gemini"]

    s_mock = Settings(
        GROQ_API_KEY="",
        GEMINI_API_KEY="",
        OPENAI_API_KEY="",
        ANTHROPIC_API_KEY="",
        OPENROUTER_API_KEY="",
        ENABLE_MOCK_PROVIDER=True,
    )
    assert s_mock.configured_providers() == ["mock"]


def test_inr_cost_calculation():
    # llama-3.1-8b-instant: $0.05/1M in, $0.08/1M out @ 85 INR/USD
    cost = calculate_cost_inr("groq", "llama-3.1-8b-instant", 1_000_000, 1_000_000, usd_to_inr=85.0)
    assert cost == pytest.approx((0.05 + 0.08) * 85.0, rel=1e-5)

    # Known spec lookup
    spec = find_model_spec("gemini-3.5-flash-lite", "gemini")
    assert spec is not None
    assert spec.provider == "gemini"


def test_policy_ranking_and_unknown_model_routing():
    providers = ["groq", "gemini", "openai"]

    cheapest = rank_models_for_policy("cheapest", providers, requested_model="auto")
    assert len(cheapest) >= 3
    assert cheapest[0].provider == "groq"
    assert cheapest[0].model_id == "llama-3.1-8b-instant"
    # First 3 entries must be distinct providers (cross-provider failover first)
    assert len({m.provider for m in cheapest[:3]}) == 3

    best = rank_models_for_policy("best_quality", providers, requested_model="unknown-model-xyz")
    assert best[0].provider == "openai"
    assert best[0].model_id == "gpt-4o"

    fastest = rank_models_for_policy(
        "fastest",
        providers,
        live_latencies_ms={"groq": 500.0, "gemini": 120.0, "openai": 400.0},
        requested_model="auto",
    )
    assert fastest[0].provider == "gemini"

    # Explicit known model stays first, followed immediately by distinct-provider fallbacks
    explicit = rank_models_for_policy("cheapest", providers, requested_model="gpt-4o-mini")
    assert explicit[0].model_id == "gpt-4o-mini"
    assert explicit[0].provider == "openai"
    assert all(m.provider != "openai" for m in explicit[1:3])


def test_shared_schemas():
    req = ChatCompletionRequest(
        model="auto",
        messages=[{"role": "user", "content": "Where is my biryani?"}],
        stream=True,
    )
    assert req.model == "auto"
    assert req.stream is True

    eval_req = EvalTeamCreateRequest(rpm=30, budget_inr=100.0, blocked_topics=["politics"])
    assert eval_req.rpm == 30
    assert eval_req.blocked_topics == ["politics"]

    ctx = KeyAuthContext(api_key_id="k1", team_id="t1", team_name="support")
    assert ctx.routing_policy == "cheapest"
