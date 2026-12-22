import logging
import time
from dataclasses import dataclass
from typing import Literal

from redis.exceptions import RedisError
from tomato_shared.config import get_settings
from tomato_shared.redis_client import KEY_CB_PREFIX, KEY_LATENCY_PREFIX, get_redis

logger = logging.getLogger("tomato.resilience.cb")

CircuitState = Literal["closed", "open", "half_open"]


@dataclass
class CircuitSnapshot:
    provider: str
    state: CircuitState
    consecutive_failures: int
    opened_at: float | None = None
    ewma_latency_ms: float | None = None


class CircuitBreakerManager:
    """
    Redis-backed per-provider circuit breaker + EWMA latency tracker
    with a short-TTL in-process L1 mirror for minimal hot-path overhead.
    """

    def __init__(
        self,
        failure_threshold: int | None = None,
        recovery_timeout_seconds: float | None = None,
        l1_ttl_seconds: float = 1.0,
        ewma_alpha: float = 0.3,
    ) -> None:
        settings = get_settings()
        self.failure_threshold = (
            failure_threshold if failure_threshold is not None else settings.cb_failure_threshold
        )
        self.recovery_timeout_seconds = (
            recovery_timeout_seconds
            if recovery_timeout_seconds is not None
            else float(settings.cb_recovery_timeout_seconds)
        )
        self.l1_ttl_seconds = l1_ttl_seconds
        self.ewma_alpha = ewma_alpha

        # In-process L1 caches: provider -> (expires_at_monotonic, value)
        self._cb_l1: dict[str, tuple[float, CircuitSnapshot]] = {}
        self._latency_l1: dict[str, tuple[float, float]] = {}

    def _compute_state(self, failures: int, opened_at: float | None, now: float) -> CircuitState:
        if opened_at is None or failures < self.failure_threshold:
            return "closed"
        if (now - opened_at) >= self.recovery_timeout_seconds:
            return "half_open"
        return "open"

    async def get_snapshot(self, provider: str) -> CircuitSnapshot:
        now_mono = time.monotonic()
        cached = self._cb_l1.get(provider)
        if cached and now_mono < cached[0]:
            snap = cached[1]
            # Re-evaluate open -> half_open locally in case cooldown just expired
            now_wall = time.time()
            state = self._compute_state(snap.consecutive_failures, snap.opened_at, now_wall)
            if state != snap.state:
                snap = CircuitSnapshot(
                    provider=provider,
                    state=state,
                    consecutive_failures=snap.consecutive_failures,
                    opened_at=snap.opened_at,
                    ewma_latency_ms=snap.ewma_latency_ms,
                )
            return snap

        failures = 0
        opened_at: float | None = None
        ewma_ms: float | None = None
        try:
            redis = get_redis()
            pipe = redis.pipeline(transaction=False)
            pipe.hgetall(f"{KEY_CB_PREFIX}{provider}")
            pipe.get(f"{KEY_LATENCY_PREFIX}{provider}")
            cb_raw, lat_raw = await pipe.execute()
            if cb_raw:
                failures = int(cb_raw.get("failures", 0))
                if cb_raw.get("opened_at"):
                    opened_at = float(cb_raw["opened_at"])
            if lat_raw is not None:
                ewma_ms = float(lat_raw)
        except RedisError as exc:
            logger.debug("Redis circuit breaker read failed for %s: %s", provider, exc)

        state = self._compute_state(failures, opened_at, time.time())
        snap = CircuitSnapshot(
            provider=provider,
            state=state,
            consecutive_failures=failures,
            opened_at=opened_at,
            ewma_latency_ms=ewma_ms,
        )
        self._cb_l1[provider] = (now_mono + self.l1_ttl_seconds, snap)
        if ewma_ms is not None:
            self._latency_l1[provider] = (now_mono + self.l1_ttl_seconds, ewma_ms)
        return snap

    async def get_live_latencies(self, providers: list[str]) -> dict[str, float]:
        now_mono = time.monotonic()
        result: dict[str, float] = {}
        missing: list[str] = []

        for p in providers:
            cached = self._latency_l1.get(p)
            if cached and now_mono < cached[0]:
                result[p] = cached[1]
            else:
                missing.append(p)

        if missing:
            try:
                redis = get_redis()
                keys = [f"{KEY_LATENCY_PREFIX}{p}" for p in missing]
                values = await redis.mget(*keys)
                for p, val in zip(missing, values, strict=True):
                    if val is not None:
                        fval = float(val)
                        result[p] = fval
                        self._latency_l1[p] = (now_mono + self.l1_ttl_seconds, fval)
            except RedisError as exc:
                logger.debug("Redis latency mget failed: %s", exc)

        return result

    async def record_success(self, provider: str, latency_ms: float | None = None) -> None:
        now_mono = time.monotonic()
        ewma_ms: float | None = None

        if latency_ms is not None and latency_ms > 0:
            prev_cached = self._latency_l1.get(provider)
            prev_ms = prev_cached[1] if prev_cached else None
            if prev_ms is None:
                try:
                    raw = await get_redis().get(f"{KEY_LATENCY_PREFIX}{provider}")
                    if raw is not None:
                        prev_ms = float(raw)
                except RedisError:
                    prev_ms = None
            ewma_ms = (
                round(latency_ms, 2)
                if prev_ms is None
                else round(self.ewma_alpha * latency_ms + (1.0 - self.ewma_alpha) * prev_ms, 2)
            )
            self._latency_l1[provider] = (now_mono + self.l1_ttl_seconds, ewma_ms)

        snap = CircuitSnapshot(
            provider=provider,
            state="closed",
            consecutive_failures=0,
            opened_at=None,
            ewma_latency_ms=ewma_ms,
        )
        self._cb_l1[provider] = (now_mono + self.l1_ttl_seconds, snap)

        try:
            redis = get_redis()
            pipe = redis.pipeline(transaction=False)
            pipe.delete(f"{KEY_CB_PREFIX}{provider}")
            if ewma_ms is not None:
                pipe.set(f"{KEY_LATENCY_PREFIX}{provider}", f"{ewma_ms:.2f}", ex=3600)
            await pipe.execute()
        except RedisError as exc:
            logger.debug("Redis CB record_success failed for %s: %s", provider, exc)

    async def record_failure(self, provider: str) -> CircuitSnapshot:
        now_wall = time.time()
        now_mono = time.monotonic()

        current = await self.get_snapshot(provider)
        failures = current.consecutive_failures + 1
        opened_at = current.opened_at

        # If threshold hit (or half-open probe failed), open/re-open the circuit
        if failures >= self.failure_threshold or current.state == "half_open":
            opened_at = now_wall

        state = self._compute_state(failures, opened_at, now_wall)
        snap = CircuitSnapshot(
            provider=provider,
            state=state,
            consecutive_failures=failures,
            opened_at=opened_at,
            ewma_latency_ms=current.ewma_latency_ms,
        )
        self._cb_l1[provider] = (now_mono + self.l1_ttl_seconds, snap)

        try:
            redis = get_redis()
            mapping: dict[str, str] = {"failures": str(failures)}
            if opened_at is not None:
                mapping["opened_at"] = str(opened_at)
            key = f"{KEY_CB_PREFIX}{provider}"
            pipe = redis.pipeline(transaction=False)
            pipe.hset(key, mapping=mapping)
            pipe.expire(key, int(self.recovery_timeout_seconds * 10) + 300)
            await pipe.execute()
        except RedisError as exc:
            logger.debug("Redis CB record_failure failed for %s: %s", provider, exc)

        return snap

    async def reset(self, provider: str | None = None) -> None:
        if provider is None:
            providers = list(set(self._cb_l1.keys()) | set(self._latency_l1.keys()))
            self._cb_l1.clear()
            self._latency_l1.clear()
            try:
                redis = get_redis()
                if providers:
                    keys = [f"{KEY_CB_PREFIX}{p}" for p in providers] + [
                        f"{KEY_LATENCY_PREFIX}{p}" for p in providers
                    ]
                    await redis.delete(*keys)
            except RedisError:
                pass
            return

        self._cb_l1.pop(provider, None)
        self._latency_l1.pop(provider, None)
        try:
            await get_redis().delete(
                f"{KEY_CB_PREFIX}{provider}",
                f"{KEY_LATENCY_PREFIX}{provider}",
            )
        except RedisError:
            pass

    async def get_all_snapshots(self, providers: list[str]) -> list[CircuitSnapshot]:
        return [await self.get_snapshot(p) for p in providers]


_cb_manager: CircuitBreakerManager | None = None


def get_circuit_breaker() -> CircuitBreakerManager:
    global _cb_manager
    if _cb_manager is None:
        _cb_manager = CircuitBreakerManager()
    return _cb_manager


def reset_circuit_breaker(
    failure_threshold: int | None = None,
    recovery_timeout_seconds: float | None = None,
) -> CircuitBreakerManager:
    global _cb_manager
    _cb_manager = CircuitBreakerManager(
        failure_threshold=failure_threshold,
        recovery_timeout_seconds=recovery_timeout_seconds,
    )
    return _cb_manager
