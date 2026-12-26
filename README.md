---
title: Tomato AI Platform
emoji: 🍅
colorFrom: red
colorTo: pink
sdk: docker
app_port: 7860
short_description: OpenAI-compatible AI Gateway, Control Plane & Refund Agent
---

# Tomato Internal AI Platform

**Live Demo (Hugging Face Space):** https://shantanu007-tomato-ai-platform-acciojob.hf.space  
**Space Repo:** https://huggingface.co/spaces/shantanu007/Tomato-AI-Platform-AccioJob

An internal OpenAI-compatible AI platform built for Tomato's 40 product teams: multi-provider gateway, policy routing & resilience, atomic budgets & rate limits, per-team semantic caching, English + Hindi/Devanagari PII & topic guardrails, versioned prompt registry with zero-deploy promotion, 2×2 background evals, non-blocking async tracing, shadow traffic comparison, A/B routing with online metrics, an MCP server over platform analytics, an 8-view Admin UI, and a live **Refund-Resolution Reference Agent**.

> See **[ARCHITECTURE.md](ARCHITECTURE.md)** for full system diagrams, request lifecycle sequence, PostgreSQL/`pgvector` + Redis data model, and engineering trade-offs.

---

## Feature Status

| ID | Category | Requirement | Status | Key Implementation |
|---|---|---|:---:|---|
| **M1** | Mandatory | OpenAI-compatible gateway (`POST /v1/chat/completions`), SSE streaming, tool calls, ≥ 2 providers, per-team keys | **Complete** | `OpenAICompatAdapter` (Gemini, OpenAI, Groq, OpenRouter + Gemini 3.5 `thought_signature` bridge), `AnthropicAdapter`, `MockProviderAdapter`; SHA-256 hashed `tmt_...` keys cached in Redis |
| **M2** | Mandatory | Per-route policy (`cheapest`, `fastest`, `best_quality`), unknown model (`"auto"`) routing, fallback on 429/5xx/timeouts, retries, backoff, circuit breaker, `X-Tomato-Chaos` | **Complete** | `ResilientDispatcher`, Redis-backed Circuit Breaker (`closed`/`open`/`half_open`), live EWMA latency tracker, stream-safe failover, request-isolated `X-Tomato-Chaos: fail-provider=<name>` |
| **M3** | Mandatory | Per-team token & ₹ budgets, per-key RPM, clear `429`s, usage accounting matching provider token counts | **Complete** | Single-roundtrip atomic Redis Lua pre-flight limiter, exact provider token capture (`stream_options.include_usage` + non-stream `usage`), immediate Redis deduction + async Postgres sync |
| **M4** | Mandatory | Embedding-based semantic cache, configurable similarity threshold & TTL, isolated per team, hit-rate metric | **Complete** | Local ONNX `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim) + `pgvector` HNSW cosine index filtered by `team_id`, L1 exact mirror, SSE replay, `GET /api/cache/stats` |
| **M5** | Mandatory | PII redaction (phone, email, Aadhaar, PAN) before provider & in logs, blocked topics, JSON-schema output validation + 1 automatic repair retry | **Complete** | Shared `tomato_shared.pii` redactor before outbound LLM calls AND before trace queue publishing; per-team `blocked_topics` (`400`) pre-LLM; `jsonschema` validator with 1 automatic repair retry |
| **M6** | Mandatory | Versioned prompts with `{{variables}}`, eval datasets, 2×2 prompt × model runs (accuracy, latency, cost), zero-deploy promote | **Complete** | Control Plane Prompt Registry + Redis live cache (`POST /api/prompts/{name}/promote`), Gateway `X-Tomato-Prompt` injection, `eval-worker` 2×2 matrix runner |
| **M7** | Mandatory | Non-blocking trace per request, dashboard with p50/p95 latency, error rate, spend by team | **Complete** | Gateway fire-and-forget `XADD tomato:traces` → `trace-worker` batch inserts → Postgres `percentile_cont(0.50/0.95)` observability API & Traces Explorer |
| **M8** | Mandatory | Refund-resolution reference agent with tools on mock orders DB running through gateway with visible traces | **Complete** | `refund-agent` using official `openai` SDK pointed exclusively at Gateway, 5 tools (`lookup_order`, `get_customer_history`, `check_refund_eligibility`, `issue_refund`, `escalate_to_human`), correlated `X-Tomato-Trace-Id` |
| **G1** | Good to Have | Admin UI for teams, keys, budgets, policies, prompts, evals, shadow, A/B, traces & agent | **Complete** | 8-view console served at `http://localhost:8080/` (includes inline team creation, renaming, key issuance/revocation, live policy switching) |
| **G2** | Good to Have | Load test: 50 concurrent SSE streams, gateway overhead p95 < 50 ms | **Complete** | `scripts/load_test.py` — **p50 = 8.55 ms, p95 = 28.23 ms** (pure hot path) & **p95 = 48.13 ms** (with semantic cache) |
| **G3** | Good to Have | Shadow traffic to candidate model + comparison report | **Complete** | Non-blocking `tomato:shadow` sampler → `eval-worker` candidate replay → `GET /api/shadow/report` (latency Δ, cost savings %, ONNX semantic similarity) |
| **Bonus 1** | Bonus | MCP server over the platform (*"which team spent the most yesterday?"*) | **Complete** | Official `mcp` v2 `MCPServer` (`services/mcp-server/`, `stdio` + Streamable HTTP on `:8003` / `/mcp`) with 10 tools & 2 resources |
| **Bonus 2** | Bonus | A/B routing with online metrics | **Complete** | Per-team/global `ab_experiments`, sticky user hashing, cache isolation, `X-Tomato-AB-Variant` headers, live p50/p95/error/cost metrics & Admin UI tab |
| **Bonus 3** | Bonus | PII detection for Hindi text | **Complete** | Span-preserving Devanagari numeral (`०-९`) + Hindi/Hinglish label (`फ़ोन`, `मोबाइल`, `आधार`, `पैन`) redaction before outbound providers and in logs |

---

## Setup & Quickstart

### Prerequisites
- **Docker Desktop** (or Docker Engine + Compose v2)
- **Python 3.12** & [`uv`](https://docs.astral.sh/uv/) (for local scripts/tests; Docker images install everything automatically)
- API keys for **at least 2 real LLM providers** (e.g., Gemini, OpenRouter, Groq, OpenAI, or Anthropic)

### 1. Configure Environment (`.env.example`)
Copy [`.env.example`](.env.example) to `.env` and fill in at least two provider keys:

```bash
cp .env.example .env
```

Key environment variables in [`.env.example`](.env.example):
- `ENABLE_EVAL_HOOKS=true` — enables automated grading hooks (`POST /api/eval/team`, `GET /api/eval/providers`)
- `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` — configure ≥ 2 real providers
- `ENABLE_MOCK_PROVIDER=false` — keep `false` for real traffic; used by isolated CI/load tests
- `USD_TO_INR_RATE=85.0` — INR billing conversion rate
- `DATABASE_URL` / `REDIS_URL` — Postgres 16 (`pgvector`) & Redis 7 connection strings

### 2. Boot the Full 9-Service Stack
```bash
docker compose up -d --build --wait
```

Services started: `edge` (`:8080`), `gateway` (`:8000`), `control-plane` (`:8001`), `refund-agent` (`:8002`), `mcp-server` (`:8003`), `trace-worker`, `eval-worker`, `postgres` (`:5432`), `redis` (`:6379`).

### 3. Seed Demo Teams, Prompts, Eval Dataset & Mock Orders
```bash
uv run python scripts/seed.py
```

### 4. Open the Platform
- **Admin UI (8-View Console)**: `http://localhost:8080/`
- **Gateway OpenAI Base URL**: `http://localhost:8080/v1` (or `http://localhost:8000/v1`)
- **Control Plane OpenAPI Docs**: `http://localhost:8001/docs`
- **Refund Agent OpenAPI Docs**: `http://localhost:8002/docs`
- **MCP Server (Streamable HTTP)**: `http://localhost:8080/mcp` (or `http://localhost:8003/mcp`)

### Deploy Online (Hugging Face Spaces — Docker SDK)
This repo includes a root [`Dockerfile`](Dockerfile), [`infra/hf/entrypoint.sh`](infra/hf/entrypoint.sh), and [`infra/hf/nginx.hf.conf`](infra/hf/nginx.hf.conf) built specifically for **Hugging Face Spaces** (non-root UID 1000, port `7860`, embedded PostgreSQL 16 + `pgvector` + Redis 7 + all 6 services + Nginx Admin UI, with automatic `/data` persistence when HF Persistent Storage is attached):
1. Create a new Space on Hugging Face (`SDK: Docker`, template: `Blank`).
2. Under **Settings → Variables and secrets**, add at least two provider keys as **Secrets** (e.g., `GEMINI_API_KEY`, `OPENROUTER_API_KEY`) and optionally enable **Persistent Storage** (mounted at `/data`).
3. Push this repository directly to the Space's Git URL (`git remote add hf https://huggingface.co/spaces/<username>/<space-name> && git push hf main`).
4. Once running, the live Space URL exposes the exact same contract: `/` (Admin UI), `/v1/chat/completions`, `/api/eval/team`, `/api/eval/providers`, `/agent/*`, and `/mcp`.

---

## Test Logins, Sample Credentials & Seeded Data

- **Admin UI (`http://localhost:8080/`)**: **No username/password login required** for local/demo evaluation — open the URL directly to access all 8 views (Overview, Teams & Keys, Prompt Registry, Evals Lab, Shadow Traffic, A/B Routing, Traces Explorer, and Refund Agent Playground).
- **Gateway API Keys (`Authorization: Bearer tmt_...`)**:
  - Raw API keys are SHA-256 hashed at rest and shown **once** on creation.
  - **Option A (Instant test key via Eval Hook)**:
    ```bash
    curl -s -X POST http://localhost:8080/api/eval/team \
      -H "Content-Type: application/json" \
      -d '{"rpm": 60, "budget_inr": 500, "blocked_topics": ["politics"]}'
    # Returns: {"api_key": "tmt_...", "team_id": "..."}
    ```
  - **Option B (Via Admin UI)**: Open **Teams & Keys**, click **+ Key** on any seeded team (`refund-support`, `checkout-assistant`, `search-ranking`, `vip-concierge`) or create a new team; the newly minted `tmt_...` key appears in the green banner at the top.
  - **Option C (Seed script output)**: Running `uv run python scripts/seed.py` on a fresh database prints the initial `tmt_...` keys for `checkout-assistant`, `search-ranking`, and `vip-concierge`.
- **Seeded Prompts & Eval Dataset**:
  - `refund-agent-system` (`v1` live, `v2` candidate) — system prompt for the Refund Agent
  - `order-triage` (`v1` live, `v2` strict JSON candidate) — paired with the 4-case `tomato-order-triage-v1` dataset in **Evals Lab**
- **Seeded Mock Orders for the Refund Agent Playground**:
  - `ORD-1001` (`CUST-101`, VIP) — Biryani Blues (₹500), delivered 43 mins late → eligible for automatic late-delivery refund
  - `ORD-1002` (`CUST-102`, Gold) — Truffles Burgers (₹670), missing Peri-Peri Fries → eligible for partial refund
  - `ORD-1003` (`CUST-103`, Standard, 6/8 past refunds, trust `0.35`) — Empire Restaurant (₹640), intact seal & on-time delivery → triggers `escalate_to_human`
  - `ORD-1004` (`CUST-104`, Gold) — Rameshwaram Cafe (₹430), sambar container burst & food spoiled → eligible for full refund
  - `ORD-1005` (`CUST-105`, Standard) — Meghana Foods (₹450), `in_transit` (ETA 10 mins) → tracking status / not yet eligible for refund
  - Use **Reset DB** in the Refund Agent Playground (or `POST /agent/orders/reset`) anytime to restore all 5 orders.

---

## Required Endpoints & Tool Names (Automated Grading Contract)

All required endpoints, headers, and tool names match the specification verbatim (gated by `ENABLE_EVAL_HOOKS=true` in `.env`):

- **`POST /v1/chat/completions`** — OpenAI-compatible (`Authorization: Bearer <api_key>`), supports `stream: true` (SSE), `tools` / `tool_choice`, `response_format` (`json_schema` / `json_object`), and `"model": "auto"` (or any unknown model name) routed by the team's policy.
- **`X-Tomato-Chaos: fail-provider=<name>`** — forces the gateway to treat `<name>` as failing for that request only (without tripping the shared circuit breaker) and transparently fall back to a healthy provider.
- **`POST /api/eval/team`** — accepts optional `{"rpm", "budget_inr", "blocked_topics"}`, creates a team with 1 API key, and returns `{"api_key", "team_id"}`.
- **`GET /api/eval/providers`** — returns `{"providers": ["<name>", ...]}` matching the exact provider names accepted by `X-Tomato-Chaos`.
- **Refund Agent Tools** (`services/refund-agent/src/tomato_refund_agent/agent.py`):
  `lookup_order`, `get_customer_history`, `check_refund_eligibility`, `issue_refund`, `escalate_to_human`.

Verify the full contract against a live deployment in one command:
```bash
uv run python scripts/eval_contract_check.py --base-url http://localhost:8080
```
Latest live verification against Docker Compose (`http://localhost:8080`): **14/14 PASSED** (health, eval hooks, chat, SSE streaming, chaos failover across all configured providers, RPM 429, INR budget 429, semantic cache HIT, blocked topics, PII redaction, JSON schema validation, async traces, and Refund Agent orders DB).

---

## G2 Load Test Benchmarks (50 Concurrent SSE Streams)

Reproduce pure gateway overhead (excluding external LLM provider latency) using the built-in self-contained load tester:

```bash
uv run python scripts/load_test.py --self-contained --concurrency 50 --total-requests 200 --with-cache
```

| Benchmark Mode | Concurrency | Success Rate | Throughput | Gateway Overhead **p50** | Gateway Overhead **p95** | Gateway Overhead **p99** | Target (`p95 < 50 ms`) |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **Pure Streaming Hot Path** (auth + Lua RPM/budget + guardrails + routing + SSE + async trace) | 50 | **200 / 200 (100%)** | **188.98 streams/sec** | **8.55 ms** | **28.23 ms** | **33.44 ms** | **PASS (< 50 ms)** |
| **Semantic Cache Enabled** (L1 exact + `pgvector` HNSW + SSE hit replay) | 50 | **200 / 200 (100%)** | **217.68 streams/sec** | 25.49 ms | **48.13 ms** | 51.82 ms | **PASS (< 50 ms)** |

*Environment: Local Windows 11 Docker Desktop (Postgres 16 + Redis 7), single Uvicorn worker; Docker Compose runs `gateway` with `--workers 2` and Linux `uvloop`.*

---

## Bonus Features

1. **MCP Server over the Platform (`services/mcp-server/`)**: Built with the official `mcp` v2 Python SDK (`MCPServer`), exposing 10 operational tools (`get_top_spending_teams`, `ask_platform`, `get_platform_observability`, `list_teams_and_budgets`, `get_provider_health`, `search_traces`, `list_prompts`, `promote_prompt`, `get_ab_experiment_metrics`, `get_eval_runs`) and 2 resources (`tomato://spend/yesterday`, `tomato://health`) over Streamable HTTP (`http://localhost:8080/mcp`) and `stdio`:
   ```json
   {
     "mcpServers": {
       "tomato-ai-platform": {
         "command": "uv",
         "args": ["run", "python", "-m", "tomato_mcp_server.server", "--transport", "stdio"]
       }
     }
   }
   ```
2. **A/B Routing with Online Metrics**: Create experiments via `POST /api/ab/experiments` or the **A/B Routing** tab in Admin UI, with sticky `body.user` bucketing, per-variant cache isolation, `X-Tomato-AB-Variant` headers, and online p50/p95/error/cost comparison (`GET /api/ab/experiments/{id}/metrics`).
3. **Hindi / Devanagari PII Detection**: Detects and redacts Indian phone numbers (`+९१ ९८७६५४३२१०`, `फ़ोन नंबर: 98765 43210`), Aadhaar (`२३४५ ६७८९ ०१२३`), PAN (`पैन नंबर: abcde1234f`, `ABCDE१२३४F`), and emails in Hindi/Devanagari and Hinglish text while preserving surrounding Hindi words and order IDs (`ORD-1001`).

---

## Local Development & Test Suite

```bash
# Install dependencies into local .venv (Python 3.12)
uv sync --python 3.12

# Lint check
uv run ruff check .

# Run fast offline unit + integration tests (32 tests)
# Note: pause Docker trace-worker & eval-worker if running so they don't share Redis consumer groups
uv run pytest -k "not live" -v

# Run full test suite including live multi-provider, chaos, JSON schema, and Refund Agent tests (37 tests)
uv run pytest -v -s

# Run Refund Agent from CLI
uv run python -m tomato_refund_agent.cli "My order ORD-1001 arrived 43 minutes late. Call me at +91 9876543210."
```

---

## Repository Layout

```text
├── ARCHITECTURE.md                 # System diagrams, Postgres/Redis data model, trade-offs
├── README.md                       # Setup, test logins, feature status, benchmarks, AI usage log
├── .env.example                    # Documented environment variable template
├── docker-compose.yml              # Full 9-service stack
├── docker/backend.Dockerfile       # Shared uv Python 3.12 backend image
├── infra/
│   ├── nginx/nginx.conf            # SSE-safe single-port reverse proxy (:8080)
│   └── postgres/init.sql           # pgvector extension initialization
├── packages/shared/                # Config, INR pricing, SQLAlchemy+pgvector models, auth, PII (EN+HI), ONNX embeddings, prompts
├── services/
│   ├── gateway/                    # Data plane: /v1/chat/completions, adapters, resilience, Lua limits, guardrails, cache, A/B, tracing, shadow
│   ├── control-plane/              # Teams, keys, eval hooks, cache stats, observability, prompt registry, evals, shadow & A/B reports
│   ├── trace-worker/               # Async Redis Stream -> Postgres batch trace writer
│   ├── eval-worker/                # 2x2 prompt x model eval runner + shadow traffic consumer
│   ├── refund-agent/               # M8 Tomato Refund-Resolution Agent + mock orders DB
│   ├── mcp-server/                 # Bonus 1: Official MCP v2 server (Streamable HTTP + stdio)
│   └── admin-ui/                   # G1 8-view web console
├── scripts/
│   ├── seed.py                     # Idempotent demo data seeder
│   ├── load_test.py                # G2 50-concurrent-stream load tester
│   └── eval_contract_check.py      # 14-point automated grading contract verifier
└── tests/                          # 37 unit, integration, and live end-to-end pytest tests
```

---

## AI Usage Log

This project was built using **Antigravity** (agentic coding assistant) under human direction, review, and iterative task-by-task execution:

| Phase / Area | How AI Was Used | Human Verification & Interventions |
|---|---|---|
| **Architecture & Task Breakdown** | Drafted the 12-task phased implementation plan (`implementation_plan.md`) mapping every requirement (M1–M8, G1–G3, Bonus 1–3) into clean multi-service boundaries and schemas. | Reviewed task order, chose stack/providers, configured `.env` API keys, and approved each milestone before advancing. |
| **Core Platform Implementation (Tasks 1–12)** | Generated monorepo `uv` workspace scaffolding, FastAPI services (`gateway`, `control-plane`, `trace-worker`, `eval-worker`, `refund-agent`), atomic Redis Lua limiter, `pgvector` HNSW semantic cache, PII/topic/JSON-schema guardrails, 2×2 eval runner, shadow pipeline, and 8-view Admin UI. | Verified each service incrementally via Docker Compose, inspected created files, asked clarifying architecture questions, and tested the live Admin UI directly in browser (`http://localhost:8080/`). |
| **Live Provider Debugging & Hardening** | Diagnosed and resolved live provider edge cases discovered during real multi-provider testing: retired Gemini model IDs → Gemini 3.5 Flash/Lite, Gemini 3.5 multi-turn `thought_signature` bridging in `OpenAICompatAdapter`, OpenRouter reasoning-model empty-content fallback, Postgres teardown deadlocks, and Nginx upstream IP refreshes. | Supplied real multi-provider API keys and ran live verification across Gemini, OpenRouter, and OpenAI failover paths. |
| **Bonus Features (MCP, A/B Routing, Hindi PII)** | Implemented official `mcp` v2 (`MCPServer`) service after discovering v2 SDK API changes, sticky A/B routing + Admin UI tab, and Devanagari/Hinglish PII redaction. | Verified live `/mcp` handshake, UI workflows, team naming cleanup, and inline team rename feature. |
| **Verification, Benchmarks & Docs** | Authored 37 `pytest` tests, the 14-point live grading contract checker (`scripts/eval_contract_check.py`), the G2 50-stream load tester (`scripts/load_test.py`), `README.md`, and `ARCHITECTURE.md`. | Ran `ruff check`, full `pytest` suite, live `14/14` contract verification, and G2 benchmarks; reviewed and pushed all milestone commits to GitHub. |
