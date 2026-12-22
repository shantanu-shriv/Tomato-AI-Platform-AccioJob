import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from tomato_shared.config import get_settings
from tomato_shared.pricing import MODEL_CATALOG, calculate_cost_inr, rank_models_for_policy
from tomato_shared.schemas import ChatCompletionRequest, KeyAuthContext

from tomato_gateway.auth import authenticate_request
from tomato_gateway.errors import GatewayError
from tomato_gateway.providers import ProviderError, get_provider_registry

router = APIRouter(prefix="/v1", tags=["openai-gateway"])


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
    enabled_providers = registry.provider_names()

    if not enabled_providers:
        raise GatewayError(
            status_code=503,
            message="No LLM providers are configured on the gateway.",
            error_type="service_unavailable",
            code="no_providers_configured",
        )

    # Optional explicit provider pin header (useful for debugging / targeted tests)
    pinned_provider = (request.headers.get("x-tomato-provider") or "").strip().lower()
    if pinned_provider:
        if pinned_provider not in enabled_providers:
            raise GatewayError(
                status_code=400,
                message=f"Requested provider '{pinned_provider}' is not configured.",
                error_type="invalid_request_error",
                code="unknown_provider",
            )
        candidates = rank_models_for_policy(
            policy=auth_ctx.routing_policy,
            enabled_providers=[pinned_provider],
            requested_model=body.model,
        )
    else:
        candidates = rank_models_for_policy(
            policy=auth_ctx.routing_policy,
            enabled_providers=enabled_providers,
            requested_model=body.model,
        )

    if not candidates:
        raise GatewayError(
            status_code=503,
            message="No candidate models available for current routing policy.",
            error_type="service_unavailable",
            code="no_candidate_models",
        )

    payload = body.model_dump(exclude_none=True)
    target = candidates[0]
    adapter = registry.get(target.provider)
    if adapter is None:
        raise GatewayError(
            status_code=503,
            message=f"Adapter for provider '{target.provider}' unavailable.",
            error_type="service_unavailable",
            code="adapter_unavailable",
        )

    try:
        if body.stream:
            stream_session = await adapter.chat_completion_stream(target.model_id, payload)
            pre_stream_overhead_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
            headers = {
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Tomato-Request-Id": request_id,
                "X-Tomato-Provider": stream_session.provider,
                "X-Tomato-Model": stream_session.model,
                "X-Tomato-Policy": auth_ctx.routing_policy,
                "X-Tomato-Gateway-Overhead-Ms": str(pre_stream_overhead_ms),
            }
            return StreamingResponse(
                stream_session.chunks,
                media_type="text/event-stream",
                headers=headers,
            )

        result = await adapter.chat_completion(target.model_id, payload)
    except ProviderError as exc:
        raise GatewayError(
            status_code=exc.status_code if 400 <= exc.status_code < 600 else 502,
            message=f"Upstream provider '{exc.provider}' error: {exc.message}",
            error_type="upstream_provider_error",
            code="provider_error",
        ) from exc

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
        "X-Tomato-Policy": auth_ctx.routing_policy,
        "X-Tomato-Cost-INR": f"{cost_inr:.6f}",
        "X-Tomato-Latency-Ms": str(total_latency_ms),
        "X-Tomato-Gateway-Overhead-Ms": str(overhead_ms),
    }
    return JSONResponse(content=result.response_json, headers=headers)
