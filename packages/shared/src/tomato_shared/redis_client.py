from redis.asyncio import Redis

from tomato_shared.config import get_settings

# Canonical Redis Streams
STREAM_TRACES = "tomato:traces"
STREAM_EVALS = "tomato:evals"
STREAM_SHADOW = "tomato:shadow"

# Consumer Groups
GROUP_TRACES = "trace-workers"
GROUP_EVALS = "eval-workers"
GROUP_SHADOW = "shadow-workers"

# Hot-path Key Prefixes
KEY_APIKEY_PREFIX = "tomato:apikey:"
KEY_TEAM_PREFIX = "tomato:team:"
KEY_BUDGET_INR_PREFIX = "tomato:budget:inr:"
KEY_BUDGET_TOKENS_PREFIX = "tomato:budget:tokens:"
KEY_RPM_PREFIX = "tomato:rpm:"
KEY_CB_PREFIX = "tomato:cb:"
KEY_LATENCY_PREFIX = "tomato:latency:"
KEY_PROMPT_LIVE_PREFIX = "tomato:prompt:live:"
KEY_CACHE_STATS_PREFIX = "tomato:cache:stats:"
KEY_AB_TEAM_PREFIX = "tomato:ab:team:"
KEY_AB_GLOBAL = "tomato:ab:global"
KEY_GEMINI_TC_PREFIX = "tomato:gemini:tc:"

_redis_client: Redis | None = None


def get_redis() -> Redis:
    global _redis_client
    if _redis_client is None:
        settings = get_settings()
        _redis_client = Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            max_connections=100,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
        )
    return _redis_client


async def close_redis() -> None:
    global _redis_client
    if _redis_client is not None:
        await _redis_client.aclose()
        _redis_client = None
