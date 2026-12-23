import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from tomato_shared.config import get_settings
from tomato_shared.pii import redact_messages
from tomato_shared.pricing import MODEL_CATALOG, calculate_cost_inr
from tomato_shared.schemas import ChatCompletionRequest, KeyAuthContext

from tomato_gateway.auth import authenticate_request
from tomato_gateway.cache import (
    build_model_bucket,
    canonicalize_messages_for_embedding,
    is_cache_eligible,
    lookup_semantic_cache,
    replay_cached_as_sse,
    schedule_cache_store,
)
from tomato_gateway.errors import GatewayError
from tomato_gateway.guardrails import (
    build_repair_messages,
    check_blocked_topics,
    extract_json_schema_requirement,
    validate_json_output,
)
from tomato_gateway.limits import enforce_limits_preflight, record_usage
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

    # M3: Atomic single-roundtrip budget & sliding-window RPM pre-flight check
    preflight = await enforce_limits_preflight(auth_ctx=auth_ctx, request_id=request_id)

    payload = body.model_dump(exclude_none=True)

    # M5 Guardrail 1: Blocked-topics policy check BEFORE any LLM or cache call
    topic_check = check_blocked_topics(payload["messages"], auth_ctx.blocked_topics)
    if topic_check.blocked:
        raise GatewayError(
            status_code=400,
            message=(
                f"Request blocked by team guardrail policy: "
                f"topic '{topic_check.matched_topic}' is not allowed."
            ),
            error_type="policy_violation",
            code="blocked_topic",
            headers={
                "X-Tomato-Request-Id": request_id,
                "X-Tomato-Guardrail-Blocked": "true",
                "X-Tomato-Blocked-Topic": topic_check.matched_topic or "",
            },
        )

    # M5 Guardrail 2: PII redaction (phone, email, Aadhaar, PAN) BEFORE provider or cache
    redacted_messages, pii_types = redact_messages(payload["messages"])
    payload["messages"] = redacted_messages

    # Per-route policy override (defaults to team's policy)
    header_policy = (request.headers.get("x-tomato-policy") or "").strip().lower()
    if header_policy:
        if header_policy not in VALID_POLICIES:
            raise GatewayError(
                status_code=400,
                message=(
                    f"Invalid X-Tomato-Policy '{header_policy}'. "
                    f"Must be one of {sorted(VALID_POLICIES)}."
                ),
                error_type="invalid_request_error",
                code="invalid_routing_policy",
            )
        effective_policy = header_policy
    else:
        effective_policy = auth_ctx.routing_policy

    pinned_provider = (request.headers.get("x-tomato-provider") or "").strip().lower() or None
    chaos_fail_providers = parse_chaos_fail_providers(request.headers.get("x-tomato-chaos"))

    # M4: Per-team semantic cache lookup
    cache_bypass = (request.headers.get("x-tomato-cache-bypass") or "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    cache_eligible = is_cache_eligible(
        payload=payload,
        auth_ctx=auth_ctx,
        chaos_active=bool(chaos_fail_providers),
        bypass_header=cache_bypass,
    )
    cache_status = "BYPASS"
    cache_prompt_text = ""
    cache_model_bucket = ""
    cache_embedding: list[float] | None = None

    if cache_eligible:
        cache_prompt_text = canonicalize_messages_for_embedding(payload["messages"])
        if cache_prompt_text:
            cache_model_bucket = build_model_bucket(
                effective_policy=effective_policy,
                requested_model=body.model,
                pinned_provider=pinned_provider,
                response_format=body.response_format,
            )
            cache_hit, cache_embedding = await lookup_semantic_cache(
                team_id=auth_ctx.team_id,
                model_bucket=cache_model_bucket,
                prompt_text=cache_prompt_text,
                threshold=auth_ctx.cache_similarity_threshold,
            )
            if cache_hit is not None:
                total_latency_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
                cached_model = str(cache_hit.response_json.get("model") or body.model)
                hit_headers = {
                    "X-RateLimit-Limit": str(preflight.rpm_limit),
                    "X-RateLimit-Remaining": str(preflight.rpm_remaining),
                    "X-Budget-Remaining-INR": (
                        f"{max(0.0, preflight.budget_inr - preflight.spent_inr_before):.6f}"
                    ),
                    "X-Tomato-Request-Id": request_id,
                    "X-Tomato-Provider": "cache",
                    "X-Tomato-Model": cached_model,
                    "X-Tomato-Policy": effective_policy,
                    "X-Tomato-Cache": "HIT",
                    "X-Tomato-Cache-Similarity": f"{cache_hit.similarity:.4f}",
                    "X-Tomato-Fallback-Used": "false",
                    "X-Tomato-Attempts": "0",
                    "X-Tomato-Cost-INR": "0.000000",
                    "X-Tomato-Latency-Ms": str(total_latency_ms),
                    "X-Tomato-Gateway-Overhead-Ms": str(total_latency_ms),
                }
                if pii_types:
                    hit_headers["X-Tomato-PII-Redacted"] = ",".join(pii_types)

                if body.stream:
                    hit_headers.update(
                        {
                            "Cache-Control": "no-cache",
                            "Connection": "keep-alive",
                            "X-Accel-Buffering": "no",
                        }
                    )
                    return StreamingResponse(
                        replay_cached_as_sse(cache_hit.response_json),
                        media_type="text/event-stream",
                        headers=hit_headers,
                    )
                return JSONResponse(content=cache_hit.response_json, headers=hit_headers)
            cache_status = "MISS"

    registry = get_provider_registry()
    cb = get_circuit_breaker()
    dispatcher = ResilientDispatcher(registry=registry, circuit_breaker=cb)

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

        async def _stream_with_accounting() -> AsyncIterator[str]:
            try:
                async for chunk in stream_session.chunks:
                    yield chunk
            finally:
                total_tokens = stream_session.total_tokens or (
                    stream_session.prompt_tokens + stream_session.completion_tokens
                )
                cost_inr = calculate_cost_inr(
                    provider=stream_session.provider,
                    model_id=stream_session.model,
                    prompt_tokens=stream_session.prompt_tokens,
                    completion_tokens=stream_session.completion_tokens,
                    usd_to_inr=settings.usd_to_inr_rate,
                )
                await record_usage(
                    auth_ctx=auth_ctx,
                    cost_inr=cost_inr,
                    total_tokens=total_tokens,
                )
                if (
                    cache_status == "MISS"
                    and cache_embedding is not None
                    and stream_session.completed
                    and stream_session.tool_calls_count == 0
                    and stream_session.response_text.strip()
                ):
                    synthesized = {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:20]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": stream_session.model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": stream_session.response_text,
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": stream_session.prompt_tokens,
                            "completion_tokens": stream_session.completion_tokens,
                            "total_tokens": total_tokens,
                        },
                    }
                    schedule_cache_store(
                        team_id=auth_ctx.team_id,
                        model_bucket=cache_model_bucket,
                        prompt_text=cache_prompt_text,
                        embedding=cache_embedding,
                        response_json=synthesized,
                        ttl_seconds=auth_ctx.cache_ttl_seconds,
                    )

        headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-RateLimit-Limit": str(preflight.rpm_limit),
            "X-RateLimit-Remaining": str(preflight.rpm_remaining),
            "X-Budget-Remaining-INR": (
                f"{max(0.0, preflight.budget_inr - preflight.spent_inr_before):.6f}"
            ),
            "X-Tomato-Request-Id": request_id,
            "X-Tomato-Provider": stream_session.provider,
            "X-Tomato-Model": stream_session.model,
            "X-Tomato-Policy": effective_policy,
            "X-Tomato-Cache": cache_status,
            "X-Tomato-Fallback-Used": "true" if outcome.fallback_used else "false",
            "X-Tomato-Attempts": str(outcome.attempts),
            "X-Tomato-Gateway-Overhead-Ms": str(pre_stream_overhead_ms),
        }
        if pii_types:
            headers["X-Tomato-PII-Redacted"] = ",".join(pii_types)
        if outcome.failed_providers:
            headers["X-Tomato-Failed-Providers"] = ",".join(outcome.failed_providers)
        return StreamingResponse(
            _stream_with_accounting(),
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
    acc_prompt_tokens = result.prompt_tokens
    acc_completion_tokens = result.completion_tokens
    acc_total_tokens = result.total_tokens or (acc_prompt_tokens + acc_completion_tokens)
    acc_cost_inr = calculate_cost_inr(
        provider=result.provider,
        model_id=result.model,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        usd_to_inr=settings.usd_to_inr_rate,
    )
    acc_provider_latency_ms = result.provider_latency_ms
    total_attempts = outcome.attempts
    fallback_used = outcome.fallback_used
    failed_providers = list(outcome.failed_providers)

    # M5 Guardrail 3: JSON-schema output validation with 1 automatic repair retry
    schema_mode, required_schema = extract_json_schema_requirement(body.response_format)
    repair_retry_used = False
    repair_succeeded: bool | None = None
    schema_valid: bool | None = None

    if schema_mode and required_schema is not None and result.tool_calls_count == 0:
        validation = validate_json_output(result.response_text, required_schema)
        if validation.valid and validation.cleaned_text is not None:
            schema_valid = True
            choices = result.response_json.get("choices") or []
            if choices and isinstance(choices[0].get("message"), dict):
                choices[0]["message"]["content"] = validation.cleaned_text
        else:
            repair_retry_used = True
            repair_payload = dict(payload)
            repair_payload["messages"] = build_repair_messages(
                original_messages=payload["messages"],
                invalid_output=result.response_text,
                validation_error=validation.error or "Invalid JSON output",
                schema=required_schema,
            )
            repair_outcome = await dispatcher.dispatch(
                policy=effective_policy,
                requested_model=body.model,
                payload=repair_payload,
                chaos_fail_providers=chaos_fail_providers,
                pinned_provider=pinned_provider,
            )
            repair_res = repair_outcome.result
            total_attempts += repair_outcome.attempts
            fallback_used = fallback_used or repair_outcome.fallback_used
            for fp in repair_outcome.failed_providers:
                if fp not in failed_providers:
                    failed_providers.append(fp)

            acc_prompt_tokens += repair_res.prompt_tokens
            acc_completion_tokens += repair_res.completion_tokens
            acc_total_tokens += repair_res.total_tokens or (
                repair_res.prompt_tokens + repair_res.completion_tokens
            )
            acc_cost_inr = round(
                acc_cost_inr
                + calculate_cost_inr(
                    provider=repair_res.provider,
                    model_id=repair_res.model,
                    prompt_tokens=repair_res.prompt_tokens,
                    completion_tokens=repair_res.completion_tokens,
                    usd_to_inr=settings.usd_to_inr_rate,
                ),
                6,
            )
            acc_provider_latency_ms += repair_res.provider_latency_ms

            re_check = validate_json_output(repair_res.response_text, required_schema)
            if re_check.valid and re_check.cleaned_text is not None:
                repair_succeeded = True
                schema_valid = True
                result = repair_res
                choices = result.response_json.get("choices") or []
                if choices and isinstance(choices[0].get("message"), dict):
                    choices[0]["message"]["content"] = re_check.cleaned_text
                result.response_json["usage"] = {
                    "prompt_tokens": acc_prompt_tokens,
                    "completion_tokens": acc_completion_tokens,
                    "total_tokens": acc_total_tokens,
                }
            else:
                repair_succeeded = False
                schema_valid = False
                await record_usage(
                    auth_ctx=auth_ctx,
                    cost_inr=acc_cost_inr,
                    total_tokens=acc_total_tokens,
                )
                raise GatewayError(
                    status_code=422,
                    message=(
                        "Model output failed JSON schema validation after 1 automatic repair retry: "
                        f"{re_check.error}"
                    ),
                    error_type="schema_validation_error",
                    code="json_schema_validation_failed",
                    headers={
                        "X-Tomato-Request-Id": request_id,
                        "X-Tomato-Schema-Valid": "false",
                        "X-Tomato-Repair-Retry": "true",
                        "X-Tomato-Repair-Succeeded": "false",
                    },
                )

    # Store validated response in per-team semantic cache asynchronously
    if (
        cache_status == "MISS"
        and cache_embedding is not None
        and result.tool_calls_count == 0
        and result.response_text.strip()
    ):
        schedule_cache_store(
            team_id=auth_ctx.team_id,
            model_bucket=cache_model_bucket,
            prompt_text=cache_prompt_text,
            embedding=cache_embedding,
            response_json=result.response_json,
            ttl_seconds=auth_ctx.cache_ttl_seconds,
        )

    new_spent_inr, _new_tokens = await record_usage(
        auth_ctx=auth_ctx,
        cost_inr=acc_cost_inr,
        total_tokens=acc_total_tokens,
    )

    total_latency_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
    overhead_ms = round(max(0.0, total_latency_ms - acc_provider_latency_ms), 2)

    headers = {
        "X-RateLimit-Limit": str(preflight.rpm_limit),
        "X-RateLimit-Remaining": str(preflight.rpm_remaining),
        "X-Budget-Remaining-INR": f"{max(0.0, auth_ctx.budget_inr - new_spent_inr):.6f}",
        "X-Tomato-Request-Id": request_id,
        "X-Tomato-Provider": result.provider,
        "X-Tomato-Model": result.model,
        "X-Tomato-Policy": effective_policy,
        "X-Tomato-Cache": cache_status,
        "X-Tomato-Fallback-Used": "true" if fallback_used else "false",
        "X-Tomato-Attempts": str(total_attempts),
        "X-Tomato-Prompt-Tokens": str(acc_prompt_tokens),
        "X-Tomato-Completion-Tokens": str(acc_completion_tokens),
        "X-Tomato-Total-Tokens": str(acc_total_tokens),
        "X-Tomato-Cost-INR": f"{acc_cost_inr:.6f}",
        "X-Tomato-Latency-Ms": str(total_latency_ms),
        "X-Tomato-Gateway-Overhead-Ms": str(overhead_ms),
    }
    if pii_types:
        headers["X-Tomato-PII-Redacted"] = ",".join(pii_types)
    if schema_valid is not None:
        headers["X-Tomato-Schema-Valid"] = "true" if schema_valid else "false"
        headers["X-Tomato-Repair-Retry"] = "true" if repair_retry_used else "false"
        if repair_succeeded is not None:
            headers["X-Tomato-Repair-Succeeded"] = "true" if repair_succeeded else "false"
    if failed_providers:
        headers["X-Tomato-Failed-Providers"] = ",".join(failed_providers)
    return JSONResponse(content=result.response_json, headers=headers)
