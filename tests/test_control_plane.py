import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from tomato_control_plane.main import app as control_plane_app
from tomato_shared import close_db, close_redis, get_redis, get_settings, init_db
from tomato_shared.auth import hash_api_key, resolve_api_key
from tomato_shared.database import get_session_factory
from tomato_shared.redis_client import KEY_APIKEY_PREFIX


@pytest.fixture(autouse=True)
async def setup_infra():
    await init_db()
    yield
    await close_redis()
    await close_db()


async def test_postgres_pgvector_and_redis_health():
    redis = get_redis()
    assert await redis.ping() is True

    async with get_session_factory()() as session:
        res = await session.execute(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        )
        assert res.scalar_one() == "vector"


async def test_teams_and_api_keys_crud_and_redis_cache():
    team_name = f"test-team-{uuid.uuid4().hex[:8]}"
    transport = ASGITransport(app=control_plane_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Create team with default key
        resp = await client.post(
            "/api/teams",
            json={
                "name": team_name,
                "routing_policy": "fastest",
                "budget_inr": 250.0,
                "blocked_topics": ["gambling"],
                "default_key_rpm": 45,
            },
        )
        assert resp.status_code == 201, resp.text
        created = resp.json()
        team_id = created["id"]
        raw_key = created["initial_api_key"]
        assert raw_key.startswith("tmt_")
        assert created["routing_policy"] == "fastest"
        assert created["budget_inr"] == 250.0
        assert created["blocked_topics"] == ["gambling"]

        # 2. Verify hot Redis auth cache populated immediately
        redis = get_redis()
        cached_raw = await redis.get(f"{KEY_APIKEY_PREFIX}{hash_api_key(raw_key)}")
        assert cached_raw is not None

        async with get_session_factory()() as session:
            ctx = await resolve_api_key(raw_key, redis, session)
            assert ctx is not None
            assert ctx.team_id == team_id
            assert ctx.rpm_limit == 45
            assert ctx.routing_policy == "fastest"

        # 3. Update team policy -> verify Redis auth cache syncs immediately
        patch_resp = await client.patch(
            f"/api/teams/{team_id}",
            json={
                "routing_policy": "best_quality",
                "budget_inr": 1000.0,
                "blocked_topics": ["gambling", "competitor"],
            },
        )
        assert patch_resp.status_code == 200
        async with get_session_factory()() as session:
            ctx = await resolve_api_key(raw_key, redis, session)
            assert ctx is not None
            assert ctx.routing_policy == "best_quality"
            assert ctx.budget_inr == 1000.0
            assert ctx.blocked_topics == ["gambling", "competitor"]

        # 4. Issue second key, then revoke it -> verify immediate rejection
        key_resp = await client.post(
            f"/api/teams/{team_id}/keys",
            json={"name": "secondary", "rpm_limit": 120},
        )
        assert key_resp.status_code == 201
        second_key = key_resp.json()["api_key"]
        second_key_id = key_resp.json()["id"]

        revoke_resp = await client.patch(
            f"/api/keys/{second_key_id}",
            json={"is_active": False},
        )
        assert revoke_resp.status_code == 200
        async with get_session_factory()() as session:
            assert await resolve_api_key(second_key, redis, session) is None

        # 5. Cleanup team -> verify key evicted
        del_resp = await client.delete(f"/api/teams/{team_id}")
        assert del_resp.status_code == 204
        async with get_session_factory()() as session:
            assert await resolve_api_key(raw_key, redis, session) is None


async def test_eval_contract_hooks(monkeypatch):
    transport = ASGITransport(app=control_plane_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # GET /api/eval/providers
        prov_resp = await client.get("/api/eval/providers")
        assert prov_resp.status_code == 200
        data = prov_resp.json()
        assert "providers" in data
        assert isinstance(data["providers"], list)
        assert data["providers"] == get_settings().configured_providers()

        # POST /api/eval/team with empty body
        empty_resp = await client.post("/api/eval/team", json={})
        assert empty_resp.status_code == 200
        empty_data = empty_resp.json()
        assert empty_data["api_key"].startswith("tmt_")
        empty_team_id = empty_data["team_id"]

        # POST /api/eval/team with custom rpm, 0.0 budget edge case, blocked_topics
        custom_resp = await client.post(
            "/api/eval/team",
            json={
                "rpm": 12,
                "budget_inr": 0.0,
                "blocked_topics": ["politics", "competitor"],
            },
        )
        assert custom_resp.status_code == 200
        custom_data = custom_resp.json()
        custom_key = custom_data["api_key"]
        custom_team_id = custom_data["team_id"]

        redis = get_redis()
        async with get_session_factory()() as session:
            ctx = await resolve_api_key(custom_key, redis, session)
            assert ctx is not None
            assert ctx.rpm_limit == 12
            assert ctx.budget_inr == 0.0
            assert ctx.blocked_topics == ["politics", "competitor"]

        # Verify 404 when eval hooks are disabled
        settings = get_settings()
        monkeypatch.setattr(settings, "enable_eval_hooks", False)
        disabled_resp = await client.get("/api/eval/providers")
        assert disabled_resp.status_code == 404

        # Cleanup created eval teams
        await client.delete(f"/api/teams/{empty_team_id}")
        await client.delete(f"/api/teams/{custom_team_id}")
