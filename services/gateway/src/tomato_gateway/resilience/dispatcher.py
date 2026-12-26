import asyncio
import json
import logging
import random
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from tomato_shared.config import get_settings
from tomato_shared.pricing import ModelSpec, find_model_spec, rank_models_for_policy

from tomato_gateway.errors import GatewayError
from tomato_gateway.providers import (
    ProviderCompletionResult,
    ProviderError,
    ProviderRegistry,
    ProviderStreamSession,
)
from tomato_gateway.resilience.circuit_breaker import CircuitBreakerManager

logger = logging.getLogger("tomato.resilience.dispatcher")

# Status codes that should trigger failover to another provider
FAILOVER_STATUS_CODES = {401, 402, 403, 404, 408, 429}

_CAPABILITY_ERROR_MARKERS = (
    "support tool use",
    "tools are not supported",
    "does not support tools",
    "tool calling is not supported",
    "no endpoints found",
    "model not found",
)


def _is_provider_capability_error(exc: ProviderError) -> bool:
    if exc.status_code != 400:
        return False
    msg = (exc.message or "").lower()
    return any(marker in msg for marker in _CAPABILITY_ERROR_MARKERS)


def _should_failover(exc: ProviderError) -> bool:
    return (
        exc.retryable
        or exc.status_code in FAILOVER_STATUS_CODES
        or exc.status_code >= 500
        or _is_provider_capability_error(exc)
    )


def _should_retry_same_provider(exc: ProviderError, has_fallback: bool) -> bool:
    # Never retry auth/billing/missing-model/capability errors on the same provider; fail over immediately.
    if exc.status_code in (401, 402, 403, 404) or _is_provider_capability_error(exc):
        return False
    # If another healthy provider exists, fail over immediately on 429 or 408/504 timeouts
    # instead of burning another full timeout window on a hanging/throttled provider.
    if has_fallback and exc.status_code in (408, 429, 504):
        return False
    return exc.retryable


@dataclass
class DispatchCompletionOutcome:
    result: ProviderCompletionResult
    fallback_used: bool = False
    failed_providers: list[str] = field(default_factory=list)
    attempts: int = 1


@dataclass
class DispatchStreamOutcome:
    session: ProviderStreamSession
    fallback_used: bool = False
    failed_providers: list[str] = field(default_factory=list)
    attempts: int = 1


class ResilientDispatcher:
    """
    Policy-aware multi-provider router with retries, exponential backoff + jitter,
    circuit breaking, streaming-safe failover, and per-request X-Tomato-Chaos support.
    """

    def __init__(
        self,
        registry: ProviderRegistry,
        circuit_breaker: CircuitBreakerManager,
        base_backoff_seconds: float = 0.15,
        total_timeout_seconds: float | None = None,
        max_retry_after_seconds: float = 3.0,
    ) -> None:
        self.registry = registry
        self.circuit_breaker = circuit_breaker
        self.base_backoff_seconds = base_backoff_seconds
        self.total_timeout_seconds = total_timeout_seconds
        self.max_retry_after_seconds = max_retry_after_seconds

    async def _build_candidate_chain(
        self,
        policy: str,
        requested_model: str,
        pinned_provider: str | None = None,
        preferred_provider: str | None = None,
        preferred_model: str | None = None,
    ) -> list[ModelSpec]:
        enabled_providers = self.registry.provider_names()
        if not enabled_providers:
            raise GatewayError(
                status_code=503,
                message="No LLM providers are configured on the gateway.",
                error_type="service_unavailable",
                code="no_providers_configured",
            )

        if pinned_provider:
            if pinned_provider not in enabled_providers:
                raise GatewayError(
                    status_code=400,
                    message=f"Requested provider '{pinned_provider}' is not configured.",
                    error_type="invalid_request_error",
                    code="unknown_provider",
                )
            target_providers = [pinned_provider]
        else:
            target_providers = enabled_providers

        live_latencies = await self.circuit_breaker.get_live_latencies(target_providers)
        ranked = rank_models_for_policy(
            policy=policy,
            enabled_providers=target_providers,
            live_latencies_ms=live_latencies,
            requested_model=requested_model,
        )
        if not ranked:
            raise GatewayError(
                status_code=503,
                message="No candidate models available for current routing policy.",
                error_type="service_unavailable",
                code="no_candidate_models",
            )

        # A/B experiment preferred variant sits first while preserving full cross-provider fallback
        if (
            preferred_provider
            and preferred_model
            and not pinned_provider
            and preferred_provider in enabled_providers
        ):
            spec = find_model_spec(preferred_model, preferred_provider) or ModelSpec(
                provider=preferred_provider,
                model_id=preferred_model,
                input_usd_per_1m=0.25,
                output_usd_per_1m=1.00,
                quality_score=85,
                baseline_latency_ms=400.0,
            )
            ranked = [
                spec,
                *[s for s in ranked if not (s.provider == spec.provider and s.model_id == spec.model_id)],
            ]

        # Separate healthy/half-open providers from open-circuit providers
        healthy: list[ModelSpec] = []
        opened: list[tuple[float, ModelSpec]] = []
        for spec in ranked:
            snap = await self.circuit_breaker.get_snapshot(spec.provider)
            if snap.state == "open":
                opened.append((snap.opened_at or 0.0, spec))
            else:
                healthy.append(spec)

        if healthy:
            return healthy

        # All providers have open circuits: probe the oldest-opened ones as graceful fallback
        opened.sort(key=lambda item: item[0])
        return [spec for _, spec in opened]

    async def _sleep_backoff(
        self,
        retry_index: int,
        retry_after_seconds: float | None = None,
        remaining_budget: float | None = None,
    ) -> None:
        if retry_after_seconds is not None and retry_after_seconds >= 0:
            delay = min(retry_after_seconds, self.max_retry_after_seconds)
        else:
            delay = self.base_backoff_seconds * (2**retry_index) + random.uniform(0.0, 0.05)
        if remaining_budget is not None:
            delay = min(delay, max(0.0, remaining_budget))
        if delay > 0:
            await asyncio.sleep(delay)

    async def dispatch(
        self,
        policy: str,
        requested_model: str,
        payload: dict[str, Any],
        chaos_fail_providers: set[str] | None = None,
        pinned_provider: str | None = None,
        preferred_provider: str | None = None,
        preferred_model: str | None = None,
    ) -> DispatchCompletionOutcome:
        settings = get_settings()
        total_budget = (
            self.total_timeout_seconds
            if self.total_timeout_seconds is not None
            else settings.provider_total_timeout_seconds
        )
        deadline = time.monotonic() + total_budget if total_budget and total_budget > 0 else None
        chaos_set = chaos_fail_providers or set()
        candidates = await self._build_candidate_chain(
            policy=policy,
            requested_model=requested_model,
            pinned_provider=pinned_provider,
            preferred_provider=preferred_provider,
            preferred_model=preferred_model,
        )

        failed_providers: list[str] = []
        last_error: ProviderError | None = None
        total_attempts = 0

        for idx, spec in enumerate(candidates):
            has_fallback = idx < (len(candidates) - 1)

            # Per-request chaos injection: fail immediately without poisoning shared circuit breaker
            if spec.provider in chaos_set:
                total_attempts += 1
                if spec.provider not in failed_providers:
                    failed_providers.append(spec.provider)
                last_error = ProviderError(
                    provider=spec.provider,
                    message=f"Simulated chaos failure for provider '{spec.provider}'",
                    status_code=503,
                    retryable=True,
                )
                logger.info("Chaos hook failed provider '%s'; falling back", spec.provider)
                continue

            adapter = self.registry.get(spec.provider)
            if adapter is None:
                continue

            max_retries = 1 if has_fallback else settings.provider_max_retries
            for retry_i in range(max_retries + 1):
                remaining = (deadline - time.monotonic()) if deadline is not None else None
                if remaining is not None and remaining <= 0.05:
                    last_error = ProviderError(
                        provider=spec.provider,
                        message=(
                            f"Overall request deadline ({total_budget:.1f}s) exceeded "
                            f"after {total_attempts} attempt(s)."
                        ),
                        status_code=504,
                        retryable=False,
                    )
                    break

                total_attempts += 1
                try:
                    coro = adapter.chat_completion(spec.model_id, payload)
                    result = (
                        await asyncio.wait_for(coro, timeout=remaining)
                        if remaining is not None
                        else await coro
                    )
                    await self.circuit_breaker.record_success(
                        spec.provider, latency_ms=result.provider_latency_ms
                    )
                    return DispatchCompletionOutcome(
                        result=result,
                        fallback_used=len(failed_providers) > 0,
                        failed_providers=failed_providers,
                        attempts=total_attempts,
                    )
                except TimeoutError:
                    exc = ProviderError(
                        provider=spec.provider,
                        message=(
                            f"Provider '{spec.provider}' exceeded overall request deadline "
                            f"({total_budget:.1f}s)."
                        ),
                        status_code=504,
                        retryable=False,
                    )
                    last_error = exc
                    await self.circuit_breaker.record_failure(spec.provider)
                    if spec.provider not in failed_providers:
                        failed_providers.append(spec.provider)
                    break
                except ProviderError as exc:
                    last_error = exc
                    logger.warning(
                        "Provider '%s' (%s) attempt %d failed [%d]: %s",
                        spec.provider,
                        spec.model_id,
                        retry_i + 1,
                        exc.status_code,
                        exc.message[:200],
                    )
                    rem_after = (deadline - time.monotonic()) if deadline is not None else None
                    if (
                        retry_i < max_retries
                        and _should_retry_same_provider(exc, has_fallback)
                        and (rem_after is None or rem_after > 0.2)
                    ):
                        await self._sleep_backoff(
                            retry_i,
                            retry_after_seconds=exc.retry_after_seconds,
                            remaining_budget=rem_after,
                        )
                        continue

                    # Record failure in circuit breaker for upstream faults (not 400 client errors)
                    if _should_failover(exc):
                        await self.circuit_breaker.record_failure(spec.provider)
                        if spec.provider not in failed_providers:
                            failed_providers.append(spec.provider)
                        break

                    # Non-failover 4xx client error: return immediately
                    raise GatewayError(
                        status_code=exc.status_code,
                        message=f"Upstream provider '{exc.provider}' rejected request: {exc.message}",
                        error_type="invalid_request_error",
                        code="provider_rejected_request",
                    ) from exc

            if deadline is not None and (deadline - time.monotonic()) <= 0.05:
                break

        status_code = (
            last_error.status_code
            if last_error is not None and 400 <= last_error.status_code < 600
            else 503
        )
        detail = last_error.message if last_error is not None else "No healthy providers available."
        raise GatewayError(
            status_code=status_code,
            message=f"All candidate providers failed ({', '.join(failed_providers)}): {detail}",
            error_type="service_unavailable",
            code="all_providers_failed",
        )

    async def dispatch_stream(
        self,
        policy: str,
        requested_model: str,
        payload: dict[str, Any],
        chaos_fail_providers: set[str] | None = None,
        pinned_provider: str | None = None,
        preferred_provider: str | None = None,
        preferred_model: str | None = None,
    ) -> DispatchStreamOutcome:
        settings = get_settings()
        total_budget = (
            self.total_timeout_seconds
            if self.total_timeout_seconds is not None
            else settings.provider_total_timeout_seconds
        )
        deadline = time.monotonic() + total_budget if total_budget and total_budget > 0 else None
        chaos_set = chaos_fail_providers or set()
        candidates = await self._build_candidate_chain(
            policy=policy,
            requested_model=requested_model,
            pinned_provider=pinned_provider,
            preferred_provider=preferred_provider,
            preferred_model=preferred_model,
        )

        failed_providers: list[str] = []
        last_error: ProviderError | None = None
        total_attempts = 0

        for idx, spec in enumerate(candidates):
            has_fallback = idx < (len(candidates) - 1)

            if spec.provider in chaos_set:
                total_attempts += 1
                if spec.provider not in failed_providers:
                    failed_providers.append(spec.provider)
                last_error = ProviderError(
                    provider=spec.provider,
                    message=f"Simulated chaos failure for provider '{spec.provider}'",
                    status_code=503,
                    retryable=True,
                )
                logger.info("Chaos hook failed streaming provider '%s'; falling back", spec.provider)
                continue

            adapter = self.registry.get(spec.provider)
            if adapter is None:
                continue

            max_retries = 1 if has_fallback else settings.provider_max_retries
            for retry_i in range(max_retries + 1):
                remaining = (deadline - time.monotonic()) if deadline is not None else None
                if remaining is not None and remaining <= 0.05:
                    last_error = ProviderError(
                        provider=spec.provider,
                        message=(
                            f"Overall stream deadline ({total_budget:.1f}s) exceeded "
                            f"after {total_attempts} attempt(s)."
                        ),
                        status_code=504,
                        retryable=False,
                    )
                    break

                total_attempts += 1
                try:
                    coro = adapter.chat_completion_stream(spec.model_id, payload)
                    stream_session = (
                        await asyncio.wait_for(coro, timeout=remaining)
                        if remaining is not None
                        else await coro
                    )
                    # Wrap chunk generator to record CB success & latency once stream completes
                    wrapped = self._wrap_stream_with_telemetry(stream_session)
                    stream_session.chunks = wrapped
                    return DispatchStreamOutcome(
                        session=stream_session,
                        fallback_used=len(failed_providers) > 0,
                        failed_providers=failed_providers,
                        attempts=total_attempts,
                    )
                except TimeoutError:
                    exc = ProviderError(
                        provider=spec.provider,
                        message=(
                            f"Streaming provider '{spec.provider}' exceeded overall deadline "
                            f"({total_budget:.1f}s)."
                        ),
                        status_code=504,
                        retryable=False,
                    )
                    last_error = exc
                    await self.circuit_breaker.record_failure(spec.provider)
                    if spec.provider not in failed_providers:
                        failed_providers.append(spec.provider)
                    break
                except ProviderError as exc:
                    last_error = exc
                    logger.warning(
                        "Streaming provider '%s' (%s) attempt %d failed [%d]: %s",
                        spec.provider,
                        spec.model_id,
                        retry_i + 1,
                        exc.status_code,
                        exc.message[:200],
                    )
                    rem_after = (deadline - time.monotonic()) if deadline is not None else None
                    if (
                        retry_i < max_retries
                        and _should_retry_same_provider(exc, has_fallback)
                        and (rem_after is None or rem_after > 0.2)
                    ):
                        await self._sleep_backoff(
                            retry_i,
                            retry_after_seconds=exc.retry_after_seconds,
                            remaining_budget=rem_after,
                        )
                        continue

                    if _should_failover(exc):
                        await self.circuit_breaker.record_failure(spec.provider)
                        if spec.provider not in failed_providers:
                            failed_providers.append(spec.provider)
                        break

                    raise GatewayError(
                        status_code=exc.status_code,
                        message=f"Upstream provider '{exc.provider}' rejected stream: {exc.message}",
                        error_type="invalid_request_error",
                        code="provider_rejected_request",
                    ) from exc

            if deadline is not None and (deadline - time.monotonic()) <= 0.05:
                break

        status_code = (
            last_error.status_code
            if last_error is not None and 400 <= last_error.status_code < 600
            else 503
        )
        detail = last_error.message if last_error is not None else "No healthy providers available."
        raise GatewayError(
            status_code=status_code,
            message=f"All candidate streaming providers failed ({', '.join(failed_providers)}): {detail}",
            error_type="service_unavailable",
            code="all_providers_failed",
        )

    def _wrap_stream_with_telemetry(
        self,
        stream_session: ProviderStreamSession,
    ) -> AsyncIterator[str]:
        inner = stream_session.chunks

        async def _gen() -> AsyncIterator[str]:
            stream_failed = False
            try:
                async for item in inner:
                    yield item
            except Exception as exc:  # noqa: BLE001
                stream_failed = True
                logger.warning(
                    "Mid-stream failure on provider '%s' (%s): %s",
                    stream_session.provider,
                    stream_session.model,
                    exc,
                )
                await self.circuit_breaker.record_failure(stream_session.provider)
                err_payload = {
                    "error": {
                        "message": f"Upstream stream interrupted on '{stream_session.provider}': {exc}",
                        "type": "upstream_stream_error",
                        "code": "stream_interrupted",
                    }
                }
                yield f"data: {json.dumps(err_payload, separators=(',', ':'))}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                if stream_session.completed and not stream_failed:
                    observed_ms = stream_session.ttft_ms or stream_session.provider_latency_ms
                    await self.circuit_breaker.record_success(
                        stream_session.provider,
                        latency_ms=observed_ms,
                    )

        return _gen()
