from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from tomato_shared import close_db, close_redis, init_db

from tomato_gateway.errors import GatewayError, openai_error_response
from tomato_gateway.limits import flush_usage_background_tasks
from tomato_gateway.providers import close_http_client, get_provider_registry
from tomato_gateway.resilience import get_circuit_breaker
from tomato_gateway.routers import chat, eval_compat


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_db()
    get_provider_registry()
    yield
    await flush_usage_background_tasks()
    await close_http_client()
    await close_redis()
    await close_db()


app = FastAPI(title="Tomato AI Gateway", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(GatewayError)
async def gateway_error_handler(_request: Request, exc: GatewayError):
    return openai_error_response(
        status_code=exc.status_code,
        message=exc.message,
        error_type=exc.error_type,
        code=exc.code,
        headers=exc.headers,
    )


app.include_router(chat.router)
app.include_router(eval_compat.router)


@app.get("/health")
async def health():
    registry = get_provider_registry()
    providers = registry.provider_names()
    snapshots = await get_circuit_breaker().get_all_snapshots(providers)
    return {
        "status": "ok",
        "service": "gateway",
        "providers": providers,
        "circuit_breakers": {
            s.provider: {
                "state": s.state,
                "consecutive_failures": s.consecutive_failures,
                "ewma_latency_ms": s.ewma_latency_ms,
            }
            for s in snapshots
        },
    }
