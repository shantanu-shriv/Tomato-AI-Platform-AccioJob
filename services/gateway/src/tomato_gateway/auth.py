from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession
from tomato_shared.auth import resolve_api_key
from tomato_shared.database import get_db_session
from tomato_shared.redis_client import get_redis
from tomato_shared.schemas import KeyAuthContext

from tomato_gateway.errors import GatewayError


async def authenticate_request(
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> KeyAuthContext:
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

    ctx = await resolve_api_key(raw_key, get_redis(), session)
    if ctx is None:
        raise GatewayError(
            status_code=401,
            message="Invalid or revoked API key.",
            error_type="authentication_error",
            code="invalid_api_key",
        )
    return ctx
