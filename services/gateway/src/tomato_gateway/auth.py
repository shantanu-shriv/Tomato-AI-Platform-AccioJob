import logging

from fastapi import Request
from redis.exceptions import RedisError
from tomato_shared.auth import hash_api_key, resolve_api_key
from tomato_shared.database import get_session_factory
from tomato_shared.redis_client import KEY_APIKEY_PREFIX, get_redis
from tomato_shared.schemas import KeyAuthContext

from tomato_gateway.errors import GatewayError

logger = logging.getLogger("tomato.gateway.auth")


async def authenticate_request(request: Request) -> KeyAuthContext:
    auth_header = request.headers.get("authorization") or ""
    if not auth_header.lower().startswith("bearer "):
        raise GatewayError(
            status_code=401,
            message="Missing or invalid Authorization header. Expected 'Bearer <api_key>'.",
            error_type="authentication_error",
            code="invalid_api_key",
        )

    raw_key = auth_header[7:].strip()
    if not raw_key:
        raise GatewayError(
            status_code=401,
            message="API key cannot be empty.",
            error_type="authentication_error",
            code="invalid_api_key",
        )

    redis = get_redis()
    # Zero-DB hot path: read Redis L1 directly without opening an SQLAlchemy session
    key_hash = hash_api_key(raw_key)
    try:
        cached = await redis.get(f"{KEY_APIKEY_PREFIX}{key_hash}")
        if cached:
            ctx = KeyAuthContext.model_validate_json(cached)
            if ctx.is_active:
                return ctx
            raise GatewayError(
                status_code=401,
                message="Invalid or revoked API key.",
                error_type="authentication_error",
                code="invalid_api_key",
            )
    except GatewayError:
        raise
    except RedisError as exc:
        logger.debug("Redis auth hot lookup skipped: %s", exc)

    async with get_session_factory()() as session:
        ctx = await resolve_api_key(raw_key, redis, session)
    if ctx is None:
        raise GatewayError(
            status_code=401,
            message="Invalid or revoked API key.",
            error_type="authentication_error",
            code="invalid_api_key",
        )
    return ctx
