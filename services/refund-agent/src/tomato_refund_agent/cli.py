import asyncio
import json
import sys

from tomato_shared import close_db, close_redis, init_db

from tomato_refund_agent.agent import TomatoRefundAgent, ensure_refund_agent_bootstrap


async def _run(message: str) -> None:
    await init_db()
    try:
        api_key = await ensure_refund_agent_bootstrap()
        agent = TomatoRefundAgent(api_key=api_key)
        res = await agent.resolve(user_message=message)
        print(f"\nTrace ID: {res.trace_id}")
        print(f"Total Latency: {res.total_latency_ms} ms | Total Cost: ₹{res.total_cost_inr:.6f}")
        print(f"Tool Steps ({len(res.tool_steps)}):")
        for step in res.tool_steps:
            print(f"  [Hop {step['hop']}] {step['tool']}({json.dumps(step['arguments'])})")
            print(f"       -> {json.dumps(step['result'])}")
        print(f"\nAgent Reply:\n{res.reply}\n")
    finally:
        await close_redis()
        await close_db()


def main() -> None:
    prompt = (
        " ".join(sys.argv[1:]).strip()
        if len(sys.argv) > 1
        else "My order ORD-1001 arrived 43 minutes late. Call me at +91 9876543210 for a refund."
    )
    asyncio.run(_run(prompt))


if __name__ == "__main__":
    main()
