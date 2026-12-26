# Tomato Internal AI Platform

An internal OpenAI-compatible AI platform built for Tomato's 40 product teams: multi-provider gateway, policy routing & resilience, atomic budgets & rate limits, per-team semantic caching, PII & topic guardrails, versioned prompt registry with zero-deploy promotion, 2×2 background evals, non-blocking async tracing, shadow traffic comparison, a 7-view Admin UI, and a live **Refund-Resolution Reference Agent**.

---

## Architecture

```mermaid
flowchart LR
    Client["Product Teams / Eval Suite / Refund Agent"] --> Edge["Nginx Edge (:8080)"]

    Edge -->|"/v1/*"| GW["Gateway Data Plane (:8000, FastAPI)"]
    Edge -->|"/api/*"| CP["Control Plane API (:8001, FastAPI)"]
    Edge -->|"/agent/*"| Agent["Refund Agent (:8002, OpenAI SDK)"]
    Edge -->|"/"| UI["Admin UI (7-View Console)"]

    GW -->|"Auth, Lua RPM/Budgets, Circuit Breaker"| Redis["Redis 7 (Cache + Streams)"]
    GW -->|"pgvector HNSW Semantic Cache"| PG["PostgreSQL 16 + pgvector"]
    GW -->|"Streaming / Tools"| LLM1["Gemini / OpenAI / Groq / Anthropic"]
    GW -->|"Automatic Failover"| LLM2["OpenRouter / Secondary Providers"]
    GW -.->|"Non-blocking XADD"| Redis

    Redis -->|"Stream: tomato:traces"| TW["trace-worker (Batch Writer)"]
    TW -->|"Bulk Insert"| PG

    Redis -->|"Streams: tomato:evals & tomato:shadow"| EW["eval-worker (2x2 Evals & Shadow)"]
    EW -->|"Calls Gateway"| GW
    EW -->|"Results & Reports"| PG

    CP --> PG
    CP --> Redis
    Agent -->|"Only talks to LLMs via Gateway"| GW
```

### Services
| Service | Port | Responsibility |
|---|---|---|
| **`edge`** (`nginx:1.27-alpine`) | `8080` | Single-port reverse proxy (`proxy_buffering off` for SSE) + Admin UI |
| **`gateway`** | `8000` | Hot-path OpenAI-compatible API (`/v1/chat/completions`, `/v1/models`), auth, limits, guardrails, semantic cache, routing, failover, chaos hook |
| **`control-plane`** | `8001` | Teams, API keys, budgets, routing policies, prompt registry, evals API, shadow report API, observability summary & traces API, `/api/eval/*` hooks |
| **`trace-worker`** | — | Dedicated Redis Streams (`tomato:traces`) consumer group batch-writing PII-redacted traces to Postgres (never blocks requests) |
| **`eval-worker`** | — | Dedicated Redis Streams worker running 2×2 prompt × model eval jobs (`tomato:evals`) and async shadow traffic comparisons (`tomato:shadow`) |
| **`refund-agent`** | `8002` | Reference App (M8): Tomato refund-resolution agent with 5 mock-orders DB tools talking exclusively through the Gateway |
| **`postgres`** (`pgvector:pg16`) | `5432` | Control plane tables, `pgvector` HNSW semantic cache, trace store, prompt/eval tables, mock orders DB |
| **`redis`** (`redis:7-alpine`) | `6379` | Hot API key & prompt cache, atomic Lua sliding-window RPM & budgets, circuit breaker & EWMA latency, Redis Streams |

---

## Requirements Coverage

| ID | Requirement | Implementation |
|---|---|---|
| **M1** | OpenAI-compatible gateway, SSE streaming, tool calls, ≥ 2 providers, per-team keys | Pluggable adapters (`OpenAICompatAdapter` for OpenAI/Groq/Gemini/OpenRouter, `AnthropicAdapter`, `MockProviderAdapter`), Gemini 3.5 `thought_signature` multi-turn tool bridge, SHA-256 hashed `tmt_...` keys cached in Redis |
| **M2** | Per-route policy (`cheapest`, `fastest`, `best_quality`), fallback on 429/5xx/timeouts, retries, backoff, circuit breaker, `X-Tomato-Chaos` | `ResilientDispatcher`, Redis-backed Circuit Breaker (`closed`/`open`/`half_open`), live EWMA latency tracker, stream-safe HTTP 200 failover, per-request isolated `X-Tomato-Chaos: fail-provider=<name>` |
| **M3** | Per-team token & ₹ budgets, per-key RPM, clear 429s, exact provider token counts | Single-roundtrip atomic Redis Lua pre-flight limiter, exact provider token capture (`stream_options.include_usage` + non-stream `usage`), immediate Redis deduction + async Postgres sync |
| **M4** | Embedding-based semantic cache, configurable threshold & TTL, isolated per team, hit-rate metric | Local ONNX `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim) + `pgvector` HNSW cosine index strictly filtered by `team_id`, SSE hit replay, `GET /api/cache/stats` |
| **M5** | PII redaction (phone, email, Aadhaar, PAN) before provider & in logs, blocked topics, JSON-schema validation + 1 repair retry | Shared `tomato_shared.pii` redactor before outbound provider calls AND before trace publishing; per-team `blocked_topics` rejected (`400`) pre-LLM; `jsonschema` validator with 1 automatic repair retry |
| **M6** | Versioned prompts with `{{variables}}`, eval datasets, 2×2 prompt × model runs (accuracy, latency, cost), zero-deploy promotion | Control Plane Prompt Registry + Redis live-prompt cache (`POST /api/prompts/{name}/promote`), Gateway `X-Tomato-Prompt` injection, `eval-worker` 2×2 matrix runner |
| **M7** | Non-blocking trace per request, p50/p95 latency, error rate, spend by team | Gateway fire-and-forget `XADD` → `tomato:traces` → `trace-worker` batch inserts → Postgres `percentile_cont(0.50/0.95)` observability summary & trace explorer |
| **M8** | Refund-resolution reference agent on mock orders DB through gateway with visible traces | `refund-agent` using official `openai` SDK pointed at Gateway, 5 tools (`lookup_order`, `get_customer_history`, `check_refund_eligibility`, `issue_refund`, `escalate_to_human`), correlated multi-hop `X-Tomato-Trace-Id` |
| **G1** | Admin UI for teams, keys, budgets, policies, prompts, evals, traces & agent | 7-view console at `http://localhost:8080/` |
| **G2** | Load test: 50 concurrent streams, gateway overhead p95 < 50 ms | `scripts/load_test.py` — **p50 = 8.55 ms, p95 = 28.23 ms** (details below) |
| **G3** | Shadow traffic to candidate model + comparison report | Non-blocking `tomato:shadow` sampler → `eval-worker` candidate replay → `GET /api/shadow/report` (latency Δ, cost savings %, ONNX semantic agreement) |
| **Bonus 1** | MCP server over the platform (*"which team spent the most yesterday?"*) | Official `FastMCP` server (`services/mcp-server/`, `stdio` + Streamable HTTP on `:8003` / `/mcp`) with 10 tools & 2 resources |
| **Bonus 2** | A/B routing with online metrics | Per-team/global `ab_experiments` with sticky user hashing, cache isolation, `X-Tomato-AB-Variant` headers, and live p50/p95/error/cost online metrics (`GET /api/ab/experiments/{id}/metrics`) |
| **Bonus 3** | PII detection for Hindi text | Span-preserving Devanagari numeral (`०-९`) + Hindi/Hinglish context-label (`फ़ोन`, `मोबाइल`, `आधार`, `पैन`) redaction before outbound providers and in logs |

---

## Quickstart (Docker Compose)

1. **Configure `.env`**:
   ```bash
   cp .env.example .env
   # Add at least 2 real LLM provider API keys (e.g. GEMINI_API_KEY, OPENROUTER_API_KEY, GROQ_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY)
   ```

2. **Boot the full 8-service stack**:
   ```bash
   docker compose up -d --build --wait
   ```

3. **Seed demo teams, prompts (`v1` & `v2`), eval dataset, and mock orders**:
   ```bash
   uv run python scripts/seed.py
   ```

4. **Open the Admin UI & Refund Agent Playground**:
   - **Admin UI**: `http://localhost:8080/`
   - **Gateway OpenAI Base URL**: `http://localhost:8080/v1` (or `http://localhost:8000/v1`)
   - **Control Plane API Docs**: `http://localhost:8001/docs`
   - **Refund Agent API Docs**: `http://localhost:8002/docs`

---

## Automated Grading Contract

Ensure `ENABLE_EVAL_HOOKS=true` in `.env` (enabled by default):

- **`POST /api/eval/team`** — accepts optional `{"rpm", "budget_inr", "blocked_topics"}`, creates a team with 1 API key, returns `{"api_key", "team_id"}`.
- **`GET /api/eval/providers`** — returns `{"providers": ["<name>", ...]}` matching the exact names accepted by `X-Tomato-Chaos`.
- **`POST /v1/chat/completions`** — OpenAI-compatible (`Authorization: Bearer <api_key>`), supports `stream: true`, `tools` / `tool_choice`, `response_format` (`json_schema` / `json_object`), and `"model": "auto"` (or any unknown model name) routed by team policy.
- **Chaos Header** — `X-Tomato-Chaos: fail-provider=<name>` fails that provider for that single request (without tripping the shared circuit breaker) and transparently falls back to a healthy provider.

Verify the full contract against a live deployment in one command:
```bash
uv run python scripts/eval_contract_check.py --base-url http://localhost:8080
```

Latest run against Docker Compose (`http://localhost:8080`): **14/14 PASSED** (health, eval hooks, chat, SSE streaming, chaos failover across all providers, RPM 429, INR budget 429, semantic cache HIT `sim=0.9277`, blocked topics, PII redaction, JSON schema validation, async traces, and Refund Agent orders DB).

---

## G2 Load Test Benchmarks (50 Concurrent SSE Streams)

Command to reproduce (boots a live Uvicorn Gateway against the deterministic low-latency mock upstream to isolate pure gateway overhead excluding external LLM provider latency):

```bash
uv run python scripts/load_test.py --self-contained --concurrency 50 --total-requests 200 --with-cache
```

### Measured Results (50 Concurrent SSE Streams, 200 Requests)

| Benchmark Mode | Concurrency | Success Rate | Throughput | Gateway Overhead **p50** | Gateway Overhead **p95** | Gateway Overhead **p99** | Target (`p95 < 50 ms`) |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **Pure Streaming Hot Path** (auth + Lua RPM/budget + guardrails + routing + SSE + async trace) | 50 | **200 / 200 (100%)** | **188.98 streams/sec** | **8.55 ms** | **28.23 ms** | **33.44 ms** | **PASS (< 50 ms)** |
| **Semantic Cache Enabled** (L1 exact + `pgvector` HNSW + SSE hit replay) | 50 | **200 / 200 (100%)** | **217.68 streams/sec** | 25.49 ms | **48.13 ms** | 51.82 ms | **PASS (< 50 ms)** |

*Environment: Local Windows 11 Docker Desktop (Postgres 16 + Redis 7), single Uvicorn worker; production Docker Compose runs `gateway` with `--workers 2` and Linux `uvloop`.*

---

## Bonus Features

### 1. MCP Server over the Platform (`services/mcp-server/`)
Built with the official `mcp` Python SDK (`FastMCP`), exposing 10 operational tools (`get_top_spending_teams`, `ask_platform`, `get_platform_observability`, `list_teams_and_budgets`, `get_provider_health`, `search_traces`, `list_prompts`, `promote_prompt`, `get_ab_experiment_metrics`, `get_eval_runs`) and 2 resources (`tomato://spend/yesterday`, `tomato://health`).

- **Streamable HTTP (running in Docker Compose)**: `http://localhost:8003/mcp` (and `http://localhost:8080/mcp` via Nginx)
- **Stdio (Claude Desktop / Cursor / Antigravity MCP config)**:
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

### 2. A/B Routing with Online Metrics
- Create experiments via `POST /api/ab/experiments` (or the **A/B Routing** tab in Admin UI) specifying Variant A & Variant B provider/model, traffic split (`0.0–1.0`), and sticky user hashing (`body.user`).
- Gateway resolves active experiments from Redis (<1 ms), isolates semantic cache per variant, emits `X-Tomato-AB-Experiment` and `X-Tomato-AB-Variant`, and tags traces.
- Inspect live online p50/p95 latency, error rate, ₹ cost, and automated recommendations via `GET /api/ab/experiments/{id}/metrics`.

### 3. Hindi / Devanagari PII Detection
- Detects and redacts Indian phone numbers (`+९१ ९८७६५४३२१०`, `फ़ोन नंबर: 98765 43210`), Aadhaar (`२३४५ ६७८९ ०१२३`), PAN (`पैन नंबर: abcde1234f`, `ABCDE१२३४F`), and emails inside Hindi/Devanagari and Hinglish customer messages while preserving surrounding Devanagari words and order IDs (`ORD-1001`).

---

## Local Development & Test Suite

```bash
# Install dependencies into local .venv (Python 3.12)
uv sync --python 3.12

# Lint check
uv run ruff check .

# Run fast offline unit + integration tests (28 tests)
uv run pytest -k "not live" -v

# Run full test suite including live multi-provider, chaos, JSON schema, and Refund Agent tests (33 tests)
uv run pytest -v -s

# Run Refund Agent from CLI
uv run python -m tomato_refund_agent.cli "My order ORD-1001 arrived 43 minutes late. Call me at +91 9876543210."
```

---

## Repository Layout

```text
├── docker-compose.yml              # Full 8-service stack
├── docker/backend.Dockerfile       # Shared uv Python 3.12 backend image
├── infra/
│   ├── nginx/nginx.conf            # SSE-safe single-port reverse proxy
│   └── postgres/init.sql           # pgvector extension init
├── packages/shared/                # Config, pricing (INR), SQLAlchemy+pgvector models, auth, PII, ONNX embeddings, prompts
├── services/
│   ├── gateway/                    # Data plane: /v1/chat/completions, adapters, resilience, Lua limits, guardrails, semantic cache, tracing, shadow
│   ├── control-plane/              # Teams, keys, eval hooks, cache stats, observability, prompt registry, evals, shadow reports
│   ├── trace-worker/               # Async Redis Stream -> Postgres batch trace writer
│   ├── eval-worker/                # 2x2 prompt x model eval runner + shadow traffic consumer
│   ├── refund-agent/               # M8 Tomato Refund-Resolution Agent + mock orders DB
│   └── admin-ui/                   # G1 7-view web console
├── scripts/
│   ├── seed.py                     # Idempotent demo data seeder
│   ├── load_test.py                # G2 50-concurrent-stream load tester
│   └── eval_contract_check.py      # 14-point automated grading contract verifier
└── tests/                          # 33 unit, integration, and live end-to-end pytest tests
```
