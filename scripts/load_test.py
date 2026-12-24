"""
G2 Load Test Harness:
Fires 50 concurrent SSE streams against the Tomato AI Gateway and measures
gateway overhead (provider time excluded), asserting p95 < 50 ms.

Usage:
  # Self-contained benchmark (boots a live local Uvicorn Gateway with mock upstream):
  uv run python scripts/load_test.py --self-contained --concurrency 50 --total-requests 200

  # Against an already running Gateway / Edge URL:
  uv run python scripts/load_test.py --base-url http://localhost:8000 --concurrency 50 --total-requests 200
"""

import argparse
import asyncio
import os
import subprocess
import sys
import time
from dataclasses import dataclass

import httpx


@dataclass
class StreamSample:
    status_code: int
    gw_overhead_ms: float
    client_ttft_ms: float
    total_ms: float
    chunks: int
    saw_done: bool
    cache_status: str
    error: str | None = None


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 2)


async def run_single_stream(
    client: httpx.AsyncClient,
    api_key: str,
    idx: int,
    provider: str | None,
    bypass_cache: bool,
) -> StreamSample:
    headers = {"Authorization": f"Bearer {api_key}"}
    if provider:
        headers["X-Tomato-Provider"] = provider
    if bypass_cache:
        headers["X-Tomato-Cache-Bypass"] = "true"

    payload = {
        "model": "auto",
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Order status stream check #{idx % 10}: Where is my Hyderabadi biryani?"
                ),
            }
        ],
        "stream": True,
    }

    t0 = time.perf_counter()
    ttft_ms = 0.0
    chunks = 0
    saw_done = False

    try:
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30.0,
        ) as resp:
            gw_hdr = resp.headers.get("x-tomato-gateway-overhead-ms")
            gw_ms = float(gw_hdr) if gw_hdr is not None else 0.0
            cache_st = resp.headers.get("x-tomato-cache", "UNKNOWN")

            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                return StreamSample(
                    status_code=resp.status_code,
                    gw_overhead_ms=gw_ms,
                    client_ttft_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    chunks=0,
                    saw_done=False,
                    cache_status=cache_st,
                    error=body,
                )

            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                if chunks == 0:
                    ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    saw_done = True
                    break
                chunks += 1

            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return StreamSample(
                status_code=200,
                gw_overhead_ms=gw_ms,
                client_ttft_ms=ttft_ms or total_ms,
                total_ms=total_ms,
                chunks=chunks,
                saw_done=saw_done,
                cache_status=cache_st,
            )
    except Exception as exc:  # noqa: BLE001
        return StreamSample(
            status_code=0,
            gw_overhead_ms=0.0,
            client_ttft_ms=0.0,
            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            chunks=0,
            saw_done=False,
            cache_status="ERR",
            error=str(exc),
        )


async def run_load_test(
    base_url: str,
    concurrency: int,
    total_requests: int,
    provider: str | None,
    bypass_cache: bool,
    warmup: int = 10,
) -> dict:
    limits = httpx.Limits(
        max_connections=max(concurrency * 2, 120),
        max_keepalive_connections=max(concurrency, 60),
    )
    async with httpx.AsyncClient(base_url=base_url, limits=limits) as client:
        # Provision high-RPM eval team for load testing
        team_resp = await client.post(
            "/api/eval/team",
            json={"rpm": 50000, "budget_inr": 100000.0},
            timeout=10.0,
        )
        team_resp.raise_for_status()
        api_key = team_resp.json()["api_key"]

        # Warmup requests (fills HTTP keepalive pool, Redis key cache, and ONNX model cache)
        await asyncio.gather(
            *[
                run_single_stream(client, api_key, i, provider, bypass_cache)
                for i in range(warmup)
            ]
        )

        sem = asyncio.Semaphore(concurrency)

        async def _bounded(idx: int) -> StreamSample:
            async with sem:
                return await run_single_stream(client, api_key, idx, provider, bypass_cache)

        t_start = time.perf_counter()
        samples = await asyncio.gather(*[_bounded(i) for i in range(total_requests)])
        wall_s = time.perf_counter() - t_start

    ok = [s for s in samples if s.status_code == 200 and s.saw_done]
    failed = [s for s in samples if not (s.status_code == 200 and s.saw_done)]
    gw_overheads = [s.gw_overhead_ms for s in ok]
    ttfts = [s.client_ttft_ms for s in ok]
    totals = [s.total_ms for s in ok]
    cache_hits = sum(1 for s in ok if s.cache_status == "HIT")

    report = {
        "base_url": base_url,
        "concurrency": concurrency,
        "total_requests": total_requests,
        "succeeded": len(ok),
        "failed": len(failed),
        "wall_seconds": round(wall_s, 3),
        "throughput_rps": round(len(ok) / max(wall_s, 0.001), 2),
        "cache_hits": cache_hits,
        "gw_overhead_p50_ms": percentile(gw_overheads, 0.50),
        "gw_overhead_p95_ms": percentile(gw_overheads, 0.95),
        "gw_overhead_p99_ms": percentile(gw_overheads, 0.99),
        "gw_overhead_max_ms": round(max(gw_overheads), 2) if gw_overheads else 0.0,
        "client_ttft_p50_ms": percentile(ttfts, 0.50),
        "client_ttft_p95_ms": percentile(ttfts, 0.95),
        "client_total_p95_ms": percentile(totals, 0.95),
    }

    mode_label = "Pure Streaming Hot Path (cache bypass)" if bypass_cache else "Semantic Cache Enabled"
    print(f"\n=== Tomato Gateway G2 Load Test ({mode_label}) ===")
    print(f"Target:           {base_url}")
    print(f"Concurrency:      {concurrency} concurrent SSE streams")
    print(f"Completed:        {report['succeeded']}/{total_requests} OK ({report['failed']} failed) in {report['wall_seconds']}s")
    print(f"Throughput:       {report['throughput_rps']} streams/sec (cache hits: {cache_hits})")
    print(
        f"Gateway Overhead: p50={report['gw_overhead_p50_ms']} ms | "
        f"p95={report['gw_overhead_p95_ms']} ms | "
        f"p99={report['gw_overhead_p99_ms']} ms | "
        f"max={report['gw_overhead_max_ms']} ms"
    )
    print(
        f"Client End-to-End: TTFT p50={report['client_ttft_p50_ms']} ms | "
        f"TTFT p95={report['client_ttft_p95_ms']} ms | "
        f"Full stream p95={report['client_total_p95_ms']} ms"
    )
    if failed:
        print(f"Sample error:     {failed[0].status_code} {failed[0].error}")
    return report


async def wait_until_ready(base_url: str, timeout_s: float = 30.0) -> None:
    deadline = time.perf_counter() + timeout_s
    async with httpx.AsyncClient() as client:
        while time.perf_counter() < deadline:
            try:
                r = await client.get(f"{base_url}/health", timeout=2.0)
                if r.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.3)
    raise RuntimeError(f"Gateway at {base_url} did not become healthy within {timeout_s}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tomato AI Gateway G2 50-stream Load Test")
    parser.add_argument("--base-url", default="http://127.0.0.1:8095")
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument("--total-requests", type=int, default=200)
    parser.add_argument("--provider", default="mock")
    parser.add_argument("--self-contained", action="store_true")
    parser.add_argument("--with-cache", action="store_true")
    args = parser.parse_args()

    proc = None
    try:
        if args.self_contained:
            env = os.environ.copy()
            env["ENABLE_MOCK_PROVIDER"] = "true"
            env["ENABLE_EVAL_HOOKS"] = "true"
            env["LOG_LEVEL"] = "WARNING"
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "tomato_gateway.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8095",
                    "--log-level",
                    "warning",
                ],
                env=env,
            )
            asyncio.run(wait_until_ready("http://127.0.0.1:8095"))

        r_bypass = asyncio.run(
            run_load_test(
                base_url=args.base_url,
                concurrency=args.concurrency,
                total_requests=args.total_requests,
                provider=args.provider or None,
                bypass_cache=True,
            )
        )
        assert r_bypass["failed"] == 0, "Expected 0 failed streams in G2 load test"
        assert r_bypass["gw_overhead_p95_ms"] < 50.0, (
            f"G2 FAILED: gateway overhead p95 {r_bypass['gw_overhead_p95_ms']} ms >= 50 ms"
        )
        print(f"\n[PASS] G2 SLA met: gateway overhead p95 = {r_bypass['gw_overhead_p95_ms']} ms (< 50 ms)")

        if args.with_cache:
            r_cache = asyncio.run(
                run_load_test(
                    base_url=args.base_url,
                    concurrency=args.concurrency,
                    total_requests=args.total_requests,
                    provider=args.provider or None,
                    bypass_cache=False,
                )
            )
            assert r_cache["failed"] == 0
            print(
                f"[PASS] Semantic Cache Load Test: p95={r_cache['gw_overhead_p95_ms']} ms, "
                f"hits={r_cache['cache_hits']}/{args.total_requests}"
            )
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    main()
