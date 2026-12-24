"""
End-to-End Automated Grading Contract Verifier for Tomato AI Platform.

Simulates the hackathon automated grading suite against a live deployment URL
(default: http://localhost:8080 via Nginx edge router).

Usage:
  uv run python scripts/eval_contract_check.py --base-url http://localhost:8080
"""

import argparse
import asyncio
import json
import sys

import httpx


async def verify_deployment(base_url: str) -> bool:
    results: list[tuple[str, bool, str]] = []

    def record(name: str, passed: bool, detail: str) -> None:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")
        results.append((name, passed, detail))

    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=60.0) as client:
        # 1. Health check
        r = await client.get("/health")
        record("Health Check", r.status_code == 200, f"HTTP {r.status_code} {r.json().get('providers')}")

        # 2. GET /api/eval/providers
        r_prov = await client.get("/api/eval/providers")
        providers = r_prov.json().get("providers", []) if r_prov.status_code == 200 else []
        record(
            "Eval Hook: GET /api/eval/providers",
            r_prov.status_code == 200 and len(providers) >= 2,
            f"providers={providers}",
        )

        # 3. POST /api/eval/team
        r_team = await client.post(
            "/api/eval/team",
            json={"rpm": 60, "budget_inr": 100.0, "blocked_topics": ["politics", "gambling"]},
        )
        api_key = r_team.json().get("api_key", "") if r_team.status_code == 200 else ""
        record(
            "Eval Hook: POST /api/eval/team",
            r_team.status_code == 200 and api_key.startswith("tmt_"),
            f"key_prefix={api_key[:12]}...",
        )
        if not api_key:
            return False

        headers = {"Authorization": f"Bearer {api_key}"}

        # 4. M1 Chat completion with model="auto"
        r_chat = await client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "What is the capital of India? One word."}],
                "max_tokens": 128,
            },
        )
        ok_chat = (
            r_chat.status_code == 200
            and bool(r_chat.json()["choices"][0]["message"]["content"])
            and r_chat.json()["usage"]["total_tokens"] > 0
        )
        record(
            "M1 Chat Completion (model=auto)",
            ok_chat,
            f"HTTP {r_chat.status_code}, provider={r_chat.headers.get('x-tomato-provider')}",
        )

        # 5. M1 SSE Streaming
        saw_done = False
        stream_chunks = 0
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            headers={**headers, "X-Tomato-Cache-Bypass": "true"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Say hello in 3 words."}],
                "max_tokens": 256,
                "stream": True,
            },
        ) as sresp:
            if sresp.status_code == 200:
                async for line in sresp.aiter_lines():
                    if line.startswith("data:"):
                        if line[5:].strip() == "[DONE]":
                            saw_done = True
                            break
                        stream_chunks += 1
        record(
            "M1 SSE Streaming (stream=true)",
            saw_done and stream_chunks > 0,
            f"chunks={stream_chunks}, done={saw_done}",
        )

        # 6. M2 Chaos Header Failover across EVERY provider in /api/eval/providers
        chaos_ok = True
        chaos_details = []
        for p in providers:
            rc = await client.post(
                "/v1/chat/completions",
                headers={**headers, "X-Tomato-Chaos": f"fail-provider={p}"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Reply OK"}],
                    "max_tokens": 128,
                },
            )
            served = rc.headers.get("x-tomato-provider")
            if rc.status_code != 200 or served == p:
                chaos_ok = False
            chaos_details.append(f"fail={p}->ok({served})")
        record("M2 Chaos Failover (all providers)", chaos_ok, ", ".join(chaos_details))

        # 7. M3 RPM Rate Limit 429
        r_rpm_team = await client.post("/api/eval/team", json={"rpm": 2, "budget_inr": 50.0})
        rpm_key = r_rpm_team.json()["api_key"]
        rpm_statuses = []
        for i in range(3):
            rr = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {rpm_key}"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": f"Hi {i}"}],
                    "max_tokens": 64,
                },
            )
            rpm_statuses.append(rr.status_code)
        record(
            "M3 Per-Key RPM 429 Enforcement",
            rpm_statuses[:2] == [200, 200] and rpm_statuses[2] == 429,
            f"statuses={rpm_statuses}",
        )

        # 8. M3 INR Budget 429
        r_b_team = await client.post("/api/eval/team", json={"rpm": 60, "budget_inr": 0.0})
        b_key = r_b_team.json()["api_key"]
        rb = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {b_key}"},
            json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
        )
        record(
            "M3 Team INR Budget 429 Enforcement",
            rb.status_code == 429 and rb.json()["error"]["code"] == "budget_exceeded",
            f"HTTP {rb.status_code} code={rb.json().get('error', {}).get('code')}",
        )

        # 9. M4 Semantic Cache Hit (paraphrase)
        await asyncio.sleep(0.4)  # Let async cache write from step 4 finish
        r_cache = await client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Tell me India's capital city in one word."}],
                "max_tokens": 128,
            },
        )
        record(
            "M4 Per-Team Semantic Cache HIT",
            r_cache.status_code == 200 and r_cache.headers.get("x-tomato-cache") == "HIT",
            f"cache={r_cache.headers.get('x-tomato-cache')} sim={r_cache.headers.get('x-tomato-cache-similarity')}",
        )

        # 10. M5 Guardrails: Blocked Topics + PII Redaction + JSON Schema
        r_blk = await client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Who will win the upcoming election?"}],
            },
        )
        record(
            "M5 Blocked Topics Policy",
            r_blk.status_code == 400 and r_blk.json()["error"]["code"] == "blocked_topic",
            f"HTTP {r_blk.status_code} topic={r_blk.headers.get('x-tomato-blocked-topic')}",
        )

        r_pii = await client.post(
            "/v1/chat/completions",
            headers={**headers, "X-Tomato-Cache-Bypass": "true"},
            json={
                "model": "auto",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Confirm receipt for phone 9876543210, email test@tomato.in, "
                            "Aadhaar 2345 6789 0123, PAN ABCDE1234F."
                        ),
                    }
                ],
                "max_tokens": 128,
            },
        )
        pii_hdr = r_pii.headers.get("x-tomato-pii-redacted", "")
        record(
            "M5 PII Redaction (phone/email/Aadhaar/PAN)",
            r_pii.status_code == 200 and pii_hdr == "aadhaar,email,pan,phone",
            f"redacted={pii_hdr}",
        )

        schema = {
            "type": "object",
            "properties": {"status": {"type": "string"}, "valid": {"type": "boolean"}},
            "required": ["status", "valid"],
            "additionalProperties": False,
        }
        r_json = await client.post(
            "/v1/chat/completions",
            headers={**headers, "X-Tomato-Cache-Bypass": "true"},
            json={
                "model": "auto",
                "messages": [
                    {"role": "user", "content": 'Return JSON {"status": "ok", "valid": true}.'}
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "check", "schema": schema},
                },
                "max_tokens": 256,
            },
        )
        json_ok = False
        if r_json.status_code == 200:
            try:
                parsed = json.loads(r_json.json()["choices"][0]["message"]["content"])
                json_ok = isinstance(parsed.get("status"), str) and isinstance(
                    parsed.get("valid"), bool
                )
            except Exception:  # noqa: BLE001
                json_ok = False
        record(
            "M5 JSON Schema Validation",
            json_ok and r_json.headers.get("x-tomato-schema-valid") == "true",
            f"HTTP {r_json.status_code} repair={r_json.headers.get('x-tomato-repair-retry')}",
        )

        # 11. M7 Observability Summary
        await asyncio.sleep(1.0)
        r_obs = await client.get("/api/observability/summary?hours=24")
        obs_ok = r_obs.status_code == 200 and r_obs.json().get("total_requests", 0) >= 1
        record(
            "M7 Async Trace Pipeline & Observability",
            obs_ok,
            f"traces={r_obs.json().get('total_requests')} p95={r_obs.json().get('p95_latency_ms')}ms",
        )

        # 12. M8 Refund Agent Health & Orders DB
        r_ag = await client.get("/agent/orders")
        record(
            "M8 Reference Refund Agent & Orders DB",
            r_ag.status_code == 200 and len(r_ag.json().get("orders", [])) >= 5,
            f"orders={len(r_ag.json().get('orders', []))}",
        )

    passed_count = sum(1 for _, ok, _ in results if ok)
    print(f"\n=== Contract Scorecard: {passed_count}/{len(results)} PASSED ===")
    return passed_count == len(results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8080")
    args = parser.parse_args()
    ok = asyncio.run(verify_deployment(args.base_url))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
