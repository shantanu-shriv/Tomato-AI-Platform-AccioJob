from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from tomato_shared import close_db, close_redis, get_settings, init_db

from tomato_control_plane.routers import (
    ab_experiments,
    cache,
    eval_hooks,
    evals,
    observability,
    prompts,
    shadow,
    teams,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_db()
    yield
    await close_redis()
    await close_db()


app = FastAPI(title="Tomato AI Control Plane", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(teams.router)
app.include_router(eval_hooks.router)
app.include_router(cache.router)
app.include_router(observability.router)
app.include_router(prompts.router)
app.include_router(evals.router)
app.include_router(shadow.router)
app.include_router(ab_experiments.router)


@app.get("/health")
async def health():
    settings = get_settings()
    return {
        "status": "ok",
        "service": "control-plane",
        "providers": settings.configured_providers(),
        "eval_hooks_enabled": settings.enable_eval_hooks,
    }
