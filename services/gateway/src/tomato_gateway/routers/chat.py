import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from tomato_shared.config import get_settings
from tomato_shared.pricing import MODEL_CATALOG, calculate_cost_inr
from tomato_shared.schemas import ChatCompletionRequest, KeyAuthContext

from tomato_gateway.auth import authenticate_request
from tomato_gateway.errors import GatewayError
from tomato_gateway.providers import get_provider_registry
from tomato_gateway.resilience import (
    ResilientDispatcher,
    get_circuit_breaker,
    parse_chaos_fail_providers,
)

router = APIRouter(prefix="/v1", tags=["openai-gateway"])

VALID_POLICIES = {"cheapest", "fastest", "best_quality"}


@router.get("/models")
async def list_models(_auth: KeyAuthContext = Depends(authenticate_request)):
    registry = get_provider_registry()
    enabled = set(registry.provider_names())
    now = int(time.time())

    data: list[dict[str, Any]] = [
        {
            "id": "auto",
            "object": "model",
            "created": now,
            "owned_by": "tomato-gateway",
        }
    ]
    for spec in MODEL_CATALOG:
        if spec.provider in enabled:
            data.append(
                {
                    "id": spec.model_id,
                    "object": "model",
                    "created": now,
                    "owned_by": spec.provider,
                }
            )
    return {"object": "list", "data": data}


@router.post("/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    auth_ctx: KeyAuthContext = Depends(authenticate_request),
):
    req_start = time.perf_counter()
    request_id = f"req_{uuid.uuid4().hex[:16]}"
    settings = get_settings()
    registry = get_provider_registry()
    cb = get_circuit_breaker()
    dispatcher = ResilientDispatcher(registry=registry, circuit_breaker=cb)

    # Per-route policy override (defaults to team's policy)
    header_policy = (request.headers.get("x-tomato-policy") or "").strip().lower()
    if header_policy:
        if header_policy not in VALID_POLICIES:
            raise GatewayError(
                status_code=400,
                message=f"Invalid X-Tomato-Policy '{header_policy}'. Must be one of {sorted(VALID_POLICIES)}.",
                error_type="invalid_request_error",
                code="invalid_routing_policy",
            )
        effective_policy = header_policy
    else:
        effective_policy = auth_ctx.routing_policy

    pinned_provider = (request.headers.get("x-tomato-provider") or "").strip().lower() or None
    chaos_fail_providers = parse_chaos_fail_providers(request.headers.get("x-tomato-chaos"))
    payload = body.model_dump(exclude_none=True)

    if body.stream:
        outcome = await dispatcher.dispatch_stream(
            policy=effective_policy,
            requested_model=body.model,
            payload=payload,
            chaos_fail_providers=chaos_fail_providers,
            pinned_provider=pinned_provider,
        )
        stream_session = outcome.session
        pre_stream_overhead_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
        headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Tomato-Request-Id": request_id,
            "X-Tomato-Provider": stream_session.provider,
            "X-Tomato-Model": stream_session.model,
            "X-Tomato-Policy": effective_policy,
            "X-Tomato-Fallback-Used": "true" if outcome.fallback_used else "false",
            "X-Tomato-Attempts": str(outcome.attempts),
            "X-Tomato-Gateway-Overhead-Ms": str(pre_stream_overhead_ms),
        }
        if outcome.failed_providers:
            headers["X-Tomato-Failed-Providers"] = ",".join(outcome.failed_providers)
        return StreamingResponse(
            stream_session.chunks,
            media_type="text/event-stream",
            headers=headers,
        )

    outcome = await dispatcher.dispatch(
        policy=effective_policy,
        requested_model=body.model,
        payload=payload,
        chaos_fail_providers=chaos_fail_providers,
        pinned_provider=pinned_provider,
    )
    result = outcome.result
    total_latency_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
    overhead_ms = round(max(0.0, total_latency_ms - result.provider_latency_ms), 2)
    cost_inr = calculate_cost_inr(
        provider=result.provider,
        model_id=result.model,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        usd_to_inr=settings.usd_to_inr_rate,
    )

    headers = {
        "X-Tomato-Request-Id": request_id,
        "X-Tomato-Provider": result.provider,
        "X-Tomato-Model": result.model,
        "X-Tomato-Policy": effective_policy,
        "X-Tomato-Fallback-Used": "true" if outcome.fallback_used else "false",
        "X-Tomato-Attempts": str(outcome.attempts),
        "X-Tomato-Cost-INR": f"{cost_inr:.6f}",
        "X-Tomato-Latency-Ms": str(total_latency_ms),
        "X-Tomato-Gateway-Overhead-Ms": str(overhead_ms),
    }
    if outcome.failed_providers:
        headers["X-Tomato-Failed-Providers"] = ",".join(outcome.failed_providers)
    return JSONResponse(content=result.response_json, headers=headers)
