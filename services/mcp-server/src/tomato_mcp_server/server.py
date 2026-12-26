import argparse
import json

from mcp.server.mcpserver import MCPServer
from tomato_shared import init_db

from tomato_mcp_server.tools import (
    execute_promote_prompt,
    query_ab_experiment_metrics,
    query_ask_platform,
    query_eval_runs,
    query_platform_observability,
    query_prompts,
    query_provider_health,
    query_teams_and_budgets,
    query_top_spending_teams,
    query_traces,
)

mcp = MCPServer(
    "Tomato AI Platform",
    instructions=(
        "MCP server for querying and operating Tomato's Internal AI Platform: "
        "team spend analytics (e.g. 'which team spent the most yesterday?'), "
        "p50/p95 latency, provider circuit breakers, traces, prompt registry promotions, "
        "eval runs, and A/B routing online metrics."
    ),
)


@mcp.tool()
async def get_top_spending_teams(period: str = "yesterday", limit: int = 5) -> str:
    """
    Find which Tomato product teams spent the most INR during a period.
    Supported periods: 'yesterday', 'today', 'last_24h', 'last_7d', 'last_30d'.
    """
    await init_db()
    return json.dumps(await query_top_spending_teams(period=period, limit=limit), indent=2)


@mcp.tool()
async def get_platform_observability(hours: int = 24, team_name: str | None = None) -> str:
    """
    Get platform observability metrics: p50/p95 latency, gateway overhead, error rate,
    total INR spend, semantic cache hit rate, fallback rate, and PII redaction counts.
    """
    await init_db()
    return json.dumps(
        await query_platform_observability(hours=hours, team_name=team_name), indent=2
    )


@mcp.tool()
async def list_teams_and_budgets() -> str:
    """List all Tomato product teams, routing policies, INR budgets, live spend, and guardrails."""
    await init_db()
    return json.dumps(await query_teams_and_budgets(), indent=2)


@mcp.tool()
async def get_provider_health() -> str:
    """Check live circuit breaker status (closed/open/half_open) and EWMA latency per LLM provider."""
    return json.dumps(await query_provider_health(), indent=2)


@mcp.tool()
async def search_traces(
    trace_id: str | None = None,
    team_name: str | None = None,
    provider: str | None = None,
    errors_only: bool = False,
    limit: int = 15,
) -> str:
    """Search PII-redacted gateway request traces or inspect all spans of a multi-hop trace_id."""
    await init_db()
    return json.dumps(
        await query_traces(
            trace_id=trace_id,
            team_name=team_name,
            provider=provider,
            errors_only=errors_only,
            limit=limit,
        ),
        indent=2,
    )


@mcp.tool()
async def list_prompts() -> str:
    """List all prompts in the Tomato Prompt Registry along with versions and live pointer."""
    await init_db()
    return json.dumps(await query_prompts(), indent=2)


@mcp.tool()
async def promote_prompt(prompt_name: str, version: int) -> str:
    """Zero-deploy promotion: flip a prompt's live version immediately across the Gateway."""
    await init_db()
    return json.dumps(await execute_promote_prompt(prompt_name=prompt_name, version=version), indent=2)


@mcp.tool()
async def get_ab_experiment_metrics(experiment_name: str | None = None) -> str:
    """Inspect online metrics (p50/p95 latency, error rate, avg INR cost) for A/B routing experiments."""
    await init_db()
    return json.dumps(await query_ab_experiment_metrics(experiment_name=experiment_name), indent=2)


@mcp.tool()
async def get_eval_runs(limit: int = 5) -> str:
    """Inspect recent 2x2 prompt x model eval runs, comparison matrices, and winning variants."""
    await init_db()
    return json.dumps(await query_eval_runs(limit=limit), indent=2)


@mcp.tool()
async def ask_platform(question: str) -> str:
    """
    Answer natural-language operational questions about Tomato's AI platform,
    such as 'which team spent the most yesterday?' or 'which providers are unhealthy?'.
    """
    await init_db()
    return json.dumps(await query_ask_platform(question=question), indent=2)


@mcp.resource("tomato://spend/yesterday")
async def resource_yesterday_spend() -> str:
    """Yesterday's top spending teams report."""
    await init_db()
    return json.dumps(await query_top_spending_teams(period="yesterday", limit=10), indent=2)


@mcp.resource("tomato://health")
async def resource_provider_health() -> str:
    """Live provider circuit breaker and latency health."""
    return json.dumps(await query_provider_health(), indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tomato AI Platform MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8003)
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
