# Tomato Internal AI Platform — Architecture

This document details the system architecture, request lifecycle, PostgreSQL (`pgvector`) + Redis data model, service boundaries, and engineering trade-offs of the **Tomato Internal AI Platform**.

---

## 1. System Architecture Diagram

The platform separates the **latency-critical Data Plane (Gateway)** from the **Control Plane**, **asynchronous background workers**, **reference application**, and **MCP operational server**.

```mermaid
flowchart LR
    subgraph Clients["Clients & Consumers"]
        Teams["40 Tomato Product Teams"]
        EvalSuite["Automated Grading Suite"]
        AdminUser["Platform Engineers (Browser)"]
        MCPClient["AI Assistants (MCP Client)"]
    end

    Edge["Nginx Edge (:8080) - SSE proxy_buffering off"]

    Teams -->|"/v1/chat/completions"| Edge
    EvalSuite -->|"/api/eval/* & /v1/*"| Edge
    AdminUser -->|"/"| Edge
    MCPClient -->|"/mcp"| Edge

    subgraph Core["Application Services"]
        GW["Gateway Data Plane (:8000) - FastAPI + uvloop"]
        CP["Control Plane API (:8001) - FastAPI"]
        Agent["Refund Agent (:8002) - OpenAI SDK + 5 Tools"]
        MCP["MCP Server (:8003) - MCPServer v2 (HTTP & stdio)"]
        UI["Admin UI - 8-View Console (Static)"]
    end

    Edge -->|"/v1/*"| GW
    Edge -->|"/api/*"| CP
    Edge -->|"/agent/*"| Agent
    Edge -->|"/mcp"| MCP
    Edge -->|"/"| UI

    Agent -->|"All LLM calls via Gateway"| GW

    subgraph Data["State, Cache & Queues"]
        Redis["Redis 7 (:6379) - Hot Cache, Lua Limits, CB, Streams"]
        PG["PostgreSQL 16 + pgvector (:5432) - Control Plane, HNSW Cache, Traces, Orders"]
    end

    subgraph Workers["Async Background Workers"]
        TW["trace-worker - Batch Trace Persister"]
        EW["eval-worker - 2x2 Evals & Shadow Replay"]
    end

    subgraph Providers["External LLM Providers"]
        P1["Gemini / OpenAI / Groq / Anthropic"]
        P2["OpenRouter / Secondary Fallbacks"]
    end

    GW -->|"Auth, Lua RPM/Budgets, CB, Prompts, A/B"| Redis
    GW -->|"L2 pgvector HNSW Cache"| PG
    GW -->|"Primary Stream / Tools"| P1
    GW -->|"Automatic Failover"| P2
    GW -.->|"Non-blocking XADD (tomato:traces, tomato:shadow)"| Redis

    Redis -->|"Stream: tomato:traces"| TW
    TW -->|"Batch INSERT"| PG

    Redis -->|"Streams: tomato:evals & tomato:shadow"| EW
    EW -->|"Executes prompts/candidates via Gateway"| GW
    EW -->|"Persists EvalResult & ShadowComparison"| PG

    CP --> PG
    CP --> Redis
    MCP --> PG
    MCP --> Redis
    Agent -->|"Mock Orders DB"| PG
```

---

## 2. Gateway Hot-Path Request Lifecycle

Every `POST /v1/chat/completions` call follows a deterministic pipeline designed to keep pure gateway overhead under 50 ms at p95 (measured **28.23 ms** at 50 concurrent SSE streams) while ensuring tracing and shadow traffic never block the caller.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client / Refund Agent
    participant G as Gateway (:8000)
    participant R as Redis 7
    participant P as Postgres + pgvector
    participant L as LLM Provider(s)
    participant W as trace-worker / eval-worker

    C->>G: POST /v1/chat/completions (Bearer tmt_..., optional X-Tomato-Chaos / X-Tomato-Prompt)
    G->>R: Lookup SHA-256(api_key) hot auth context
    alt Cache miss
        G->>P: Load Team + APIKey, warm Redis
    end
    G->>R: Single atomic Lua script (sliding-window RPM + INR & token budget check)
    alt Exceeded
        G-->>C: 429 Too Many Requests (clear budget/RPM error)
    end
    G->>G: Guardrails: blocked-topics check (400 if matched) + English & Hindi PII redaction
    opt X-Tomato-Prompt header present
        G->>R: Fetch live prompt version, render {{variables}}
    end
    G->>R: Resolve active A/B experiment (sticky user hash)
    opt Semantic cache eligible (non-tool, cache_enabled)
        G->>R: L1 exact-hash lookup
        G->>P: L2 local ONNX (384-dim) + pgvector HNSW cosine search (filtered by team_id + bucket)
        alt Cache Hit
            G-->>C: Return JSON or SSE replay (X-Tomato-Cache: HIT)
        end
    end
    G->>R: Read Circuit Breaker states + EWMA latencies and rank candidate providers by policy
    loop ResilientDispatcher (per-request X-Tomato-Chaos + retries/backoff + stream-safe failover)
        G->>L: Forward PII-redacted request (stream or sync)
        L-->>G: Response + exact provider usage tokens
    end
    opt response_format json_schema & validation fails
        G->>L: 1 automatic repair retry with schema validation errors
    end
    G->>R: Immediate INR & token deduction + EWMA/CB update
    G-->>C: Stream/Return OpenAI-compatible response
    G-->>R: Fire-and-forget XADD tomato:traces (PII-redacted) & sampled tomato:shadow
    G-->>P: Async background sync of Team spent_inr/tokens_used + cache write
    R-->>W: Consumer groups drain traces, evals, and shadow replays asynchronously
```

---

## 3. Data Model

### 3.1 PostgreSQL 16 + `pgvector` Entity-Relationship Diagram

The platform uses 14 relational/vector tables managed by SQLAlchemy 2.x async models in [`packages/shared/src/tomato_shared/models.py`](packages/shared/src/tomato_shared/models.py).

```mermaid
erDiagram
    teams ||--o{ api_keys : "has many"
    teams ||--o{ semantic_cache : "isolates by team_id"
    teams ||--o{ traces : "billed & traced to"
    teams ||--o{ shadow_comparisons : "sampled for"
    teams ||--o{ ab_experiments : "scoped to (optional)"

    prompts ||--o{ prompt_versions : "versions (1..N)"
    eval_datasets ||--o{ eval_runs : "evaluated by"
    eval_runs ||--o{ eval_results : "produces rows"

    mock_customers ||--o{ mock_orders : "places"
    mock_orders ||--o{ mock_refunds : "refunded by"

    teams {
        string id PK
        string name UK
        string routing_policy
        float budget_inr
        float spent_inr
        bigint token_budget
        bigint tokens_used
        jsonb blocked_topics
        bool cache_enabled
        float cache_similarity_threshold
        int cache_ttl_seconds
        bool shadow_enabled
        float shadow_sample_rate
        string shadow_provider
        string shadow_model
    }

    api_keys {
        string id PK
        string team_id FK
        string name
        string key_prefix
        string key_hash UK
        int rpm_limit
        bool is_active
        datetime last_used_at
    }

    semantic_cache {
        string id PK
        string team_id
        string model_bucket
        text prompt_text
        vector_384 embedding
        jsonb response_json
        int hit_count
        datetime expires_at
    }

    traces {
        string id PK
        string trace_id
        string request_id
        string team_id
        string provider
        string resolved_model
        int prompt_tokens
        int completion_tokens
        int total_tokens
        float cost_inr
        float latency_ms
        float provider_latency_ms
        float gateway_overhead_ms
        int status_code
        bool cache_hit
        bool fallback_used
        jsonb pii_redacted_types
        bool guardrail_blocked
        bool repair_retry_used
        string prompt_name
        int prompt_version
        string ab_experiment_id
        string ab_variant
    }

    prompts {
        string id PK
        string name UK
        text description
        int live_version
    }

    prompt_versions {
        string id PK
        string prompt_id FK
        int version
        text template
        jsonb variables
        string recommended_model
        text changelog
    }

    eval_datasets {
        string id PK
        string name UK
        jsonb items
    }

    eval_runs {
        string id PK
        string dataset_id FK
        string prompt_name
        jsonb versions
        jsonb models
        string status
        jsonb summary
    }

    eval_results {
        string id PK
        string run_id FK
        int item_index
        int prompt_version
        string provider
        string model
        float accuracy_score
        bool passed
        float latency_ms
        float cost_inr
    }

    shadow_comparisons {
        string id PK
        string trace_id
        string team_id
        string primary_provider
        string primary_model
        string shadow_provider
        string shadow_model
        float semantic_similarity
        float latency_delta_ms
        float cost_delta_inr
    }

    ab_experiments {
        string id PK
        string name UK
        string team_id
        bool is_active
        string variant_a_provider
        string variant_a_model
        string variant_b_provider
        string variant_b_model
        float traffic_split_b
        bool sticky_by_user
    }

    mock_customers {
        string customer_id PK
        string name
        string tier
        int total_orders
        int past_refund_count
        float trust_score
    }

    mock_orders {
        string order_id PK
        string customer_id FK
        string restaurant_name
        float total_inr
        string status
        int promised_delivery_mins
        int actual_delivery_mins
    }

    mock_refunds {
        string refund_id PK
        string order_id FK
        float amount_inr
        string reason
        string status
    }
```

### 3.2 Key Indexes & Vector Search
- **`semantic_cache`**:
  - Composite B-tree index `ix_semantic_cache_team_bucket_exp (team_id, model_bucket, expires_at)` to enforce strict multi-tenant isolation and TTL filtering.
  - `pgvector` HNSW cosine index (`vector_cosine_ops`) over `embedding Vector(384)` produced locally by `BAAI/bge-small-en-v1.5`.
- **`traces`**:
  - Composite indexes `ix_traces_team_created (team_id, created_at)` and `ix_traces_provider_created (provider, created_at)`, plus indexes on `trace_id`, `status_code`, and `ab_experiment_id` to power fast `percentile_cont(0.50)` / `percentile_cont(0.95)` observability queries and multi-hop agent trace inspection.
- **`api_keys`**:
  - Unique index on `key_hash` (SHA-256 digest of `tmt_...`); raw keys are never stored in Postgres or Redis.

### 3.3 Redis 7 Keyspace & Streams

Defined centrally in [`packages/shared/src/tomato_shared/redis_client.py`](packages/shared/src/tomato_shared/redis_client.py):

| Key / Stream Pattern | Structure | Purpose |
|---|---|---|
| `tomato:apikey:<sha256>` | JSON String (TTL) | Hot-path auth & team policy cache (zero DB hits on warm requests) |
| `tomato:rpm:<key_id>` | Sorted Set (Lua) | Atomic sliding-window per-key RPM rate limiter |
| `tomato:budget:inr:<team_id>` | Float String (Lua) | Real-time team ₹ spend counter checked atomically pre-flight |
| `tomato:budget:tokens:<team_id>` | Int String (Lua) | Real-time team token counter checked atomically pre-flight |
| `tomato:cb:<provider>` | Hash | Distributed Circuit Breaker (`state`, `failures`, `opened_at`) |
| `tomato:latency:<provider>` | Float String | Live EWMA latency (ms) feeding the `fastest` routing policy |
| `tomato:prompt:live:<name>` | JSON String | Active prompt version cache updated instantly on zero-deploy promote |
| `tomato:cache:stats:<team_id>` | Hash (`hits`, `misses`) | Per-team semantic cache hit-rate metrics |
| `tomato:ab:team:<team_id>` / `tomato:ab:global` | JSON String | Active A/B experiment config read in <1 ms on the hot path |
| `tomato:traces` (group `trace-workers`) | Redis Stream | Async trace queue drained in batches by `trace-worker` |
| `tomato:evals` (group `eval-workers`) | Redis Stream | Async 2×2 eval job queue consumed by `eval-worker` |
| `tomato:shadow` (group `shadow-workers`) | Redis Stream | Async sampled shadow-traffic queue consumed by `eval-worker` |

---

## 4. Service Boundaries & Required Contracts

| Service | Exposed Routes (via Nginx `:8080`) | Responsibility |
|---|---|---|
| **`gateway`** (`:8000`) | `POST /v1/chat/completions`, `GET /v1/models`, `GET /health` | OpenAI-compatible hot path, auth, limits, guardrails, semantic cache, routing/failover, `X-Tomato-Chaos`, A/B routing, async trace/shadow emission |
| **`control-plane`** (`:8001`) | `POST /api/eval/team`, `GET /api/eval/providers`, `/api/teams/*`, `/api/prompts/*`, `/api/evals/*`, `/api/observability/*`, `/api/traces/*`, `/api/cache/*`, `/api/shadow/*`, `/api/ab/*` | Administrative CRUD, zero-deploy prompt promotion, observability aggregations, eval/shadow/A/B APIs, automated grading hooks |
| **`trace-worker`** | *(internal)* | Consumes `tomato:traces` in batches and bulk-inserts into Postgres `traces` |
| **`eval-worker`** | *(internal)* | Consumes `tomato:evals` (2×2 prompt × model scoring) and `tomato:shadow` (candidate model replay + ONNX cosine similarity) |
| **`refund-agent`** (`:8002`) | `POST /agent/chat`, `GET /agent/orders`, `POST /agent/orders/reset` | M8 reference agent using official `openai` SDK pointed exclusively at `gateway` with 5 tools: `lookup_order`, `get_customer_history`, `check_refund_eligibility`, `issue_refund`, `escalate_to_human` |
| **`mcp-server`** (`:8003`) | `/mcp` (Streamable HTTP) + `--transport stdio` | Official `mcp` v2 `MCPServer` exposing 10 operational tools & 2 resources over platform spend, health, traces, prompts, evals, and A/B experiments |
| **`edge`** (`:8080`) | `/` (Admin UI) + reverse proxy to all services | Single entry point with `proxy_buffering off` for sub-millisecond SSE chunk delivery |

---

## 5. Key Architectural Trade-offs

| Decision | Chosen Approach | Alternative Considered | Rationale & Trade-off |
|---|---|---|---|
| **Gateway Runtime** | Python 3.12 + FastAPI + `uvloop` + persistent `httpx.AsyncClient` pool | Go (`net/http`) or Node.js | Shared Pydantic schemas, SQLAlchemy models, PII regex/Devanagari normalizer, and ONNX `fastembed` across all services via a single `uv` monorepo. Trade-off: higher per-worker memory than Go, mitigated by async I/O, `uvloop`, and 2 Uvicorn workers—still comfortably beats the G2 target (**28.23 ms** p95 vs 50 ms budget at 50 concurrent SSE streams). |
| **Semantic Cache Embeddings & Vector Store** | Local ONNX `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim) + `pgvector` HNSW + Redis L1 exact cache | External OpenAI Embeddings API + Qdrant | Eliminates external network RTT (~150–300 ms) and embedding API costs on every cache lookup, keeping semantic-cache-enabled p95 at **48.13 ms**. Consolidating into `pgvector` reduces operational footprint to one database. Trade-off: at tens of millions of cached vectors, a dedicated sharded vector store (Qdrant/Milvus) would scale out more easily. |
| **Async Pipeline Queue** | Redis Streams with Consumer Groups (`XADD` / `XREADGROUP` / `XACK`) | Apache Kafka / RabbitMQ / SQS | Reuses the existing Redis instance already needed for RPM limits and circuit breakers, with consumer-group durability and zero extra broker overhead. Trade-off: lower long-term retention and partition throughput than Kafka, which is appropriate for Tomato's 40-team internal scale and easy to swap behind the publisher/consumer interfaces. |
| **Trace Store** | PostgreSQL 16 (`traces` table with composite time-series indexes + `percentile_cont`) | ClickHouse / OpenSearch | Single SQL datastore supports transactional joins (e.g., team names, A/B experiments, MCP analytics) and native `percentile_cont(0.50/0.95)` without syncing schemas across two databases. Trade-off: for billions of traces/month, partitioning `traces` by day or migrating the `trace-worker` sink to ClickHouse would keep analytical queries fast. |
| **Budgets & Rate Limits Consistency** | Single-roundtrip atomic Redis Lua pre-flight check + immediate Redis deduction + async Postgres write-behind | Synchronous Postgres row locks (`SELECT ... FOR UPDATE`) per request | Prevents database lock contention under concurrent traffic and ensures exact `429` enforcement in <1 ms. Trade-off: brief eventual consistency window between Redis and Postgres `teams.spent_inr` (mitigated by Control Plane reading `max(postgres, redis)` for live usage displays). |
| **Chaos Hook Isolation** | Per-request `X-Tomato-Chaos: fail-provider=<name>` short-circuits only that request without mutating Redis circuit breakers | Triggering the global circuit breaker on chaos header | Ensures automated grading or engineer chaos drills never poison live traffic for other teams sharing the same provider, while still exercising the full failover, retry, and trace-recording path. |
| **Stream-Safe Failover** | Failover across providers before the first SSE content chunk is yielded; emit error event if upstream drops mid-stream | Buffering entire response before streaming | Preserves true low time-to-first-token (TTFT) for streaming clients while recovering transparently from HTTP 429, 5xx, timeouts, and empty-stream failures. |
| **Provider Tool-Call Compatibility (Gemini 3.5)** | Bounded in-memory `_GEMINI_TOOL_EXTRA_CACHE` re-attaching Gemini's `thought_signature` on multi-turn tool calls | Requiring clients to pass provider-specific fields | Keeps the gateway strictly OpenAI-compatible so unmodified clients (like the official `openai` Python SDK in `refund-agent`) work seamlessly across Gemini, OpenRouter, Groq, OpenAI, and Anthropic. Trade-off: cache is process-local (acceptable since multi-turn tool calls within a single agent run hit within seconds; in multi-node prod, move to short-TTL Redis). |
| **PII Redaction Scope** | Deterministic regex + Devanagari digit normalization (`०-९`) + Hindi/Hinglish context rules before outbound LLM calls AND before trace publishing | LLM-based PII classifier | Sub-millisecond deterministic execution on the hot path with zero external latency, zero leakage to third-party models, and explicit protection against false positives on order IDs (`ORD-1001`). Trade-off: pattern-based detection can miss unstructured free-text personal identifiers that a heavier NER model might catch. |

---

## 6. Operational Deep-Dive & 10× Scaling Analysis

### 6.1 Where the Hot Path Ends
In [`services/gateway/src/tomato_gateway/routers/chat.py`](services/gateway/src/tomato_gateway/routers/chat.py), the synchronous hot path strictly covers:
1. Nginx (`proxy_buffering off`) → Redis auth lookup → optional live prompt template render
2. Single atomic Redis Lua pre-flight check (sliding-window RPM + ₹ & token budgets)
3. Blocked-topics check (`400`) + English/Hindi PII redaction
4. Sticky A/B variant resolution → semantic cache lookup (when eligible)
5. `ResilientDispatcher` upstream call/stream → optional 1 JSON-schema repair retry → immediate Redis budget deduction
6. HTTP JSON response or final SSE `[DONE]` chunk delivered to the client

**The hot path ends immediately upon returning the response.** Tracing (`XADD tomato:traces` → `trace-worker`), sampled shadow traffic (`XADD tomato:shadow` → `eval-worker`), Postgres `teams.spent_inr` persistence, semantic cache inserts, and hit-count increments all execute off the hot path via background `asyncio.Task`s and Redis Streams.

### 6.2 Circuit Breaker Lifecycle (`CLOSED` → `OPEN` → `HALF_OPEN`)
Implemented in [`circuit_breaker.py`](services/gateway/src/tomato_gateway/resilience/circuit_breaker.py) and [`dispatcher.py`](services/gateway/src/tomato_gateway/resilience/dispatcher.py), backed by Redis (`tomato:cb:<provider>`) with a 1-second in-process L1 mirror:
- **Opening**: Retryable/failover errors (`401/402/403/408/429/5xx`/timeout) increment `consecutive_failures`. Reaching `CB_FAILURE_THRESHOLD` (default **`5`**) stamps `opened_at` and flips state to **`open`**, causing `_build_candidate_chain` to skip that provider for healthy fallbacks (if *all* providers are `open`, the oldest-opened provider is probed as a last-resort safety valve).
- **Half-Open Recovery**: After `CB_RECOVERY_TIMEOUT_SECONDS` (default **`30s`**), `_compute_state()` automatically transitions to **`half_open`** and allows a probe request.
- **Closing / Re-opening**: A successful probe calls `record_success()`, deleting the Redis key, resetting failures to `0`, updating EWMA latency (`α = 0.3`), and returning to **`closed`**. A failed probe stamps a fresh `opened_at` and re-opens for another 30s.
- **Chaos Isolation**: `X-Tomato-Chaos: fail-provider=<name>` fails over per-request *before* invoking `record_failure()`, preventing chaos tests from poisoning shared circuit breakers.

### 6.3 Preventing Wrong Answers from the Semantic Cache
Seven layered guards in [`semantic.py`](services/gateway/src/tomato_gateway/cache/semantic.py) prevent cross-tenant leaks, stale results, and false semantic hits:
1. **Tenant isolation**: Every L1 lookup and `pgvector` query enforces `WHERE team_id = :team_id`.
2. **Composite `model_bucket`**: Scoped by policy/model + pinned provider + `sha256(response_format)[:8]` + A/B variant.
3. **Full conversation canonicalization**: Embeds every message role (`system`, `user`, `assistant`), so promoted prompt versions or multi-turn histories do not collide.
4. **Stateful & stochastic bypass (`is_cache_eligible`)**: Automatically skips cache when `tools` / `tool_calls` / `role == "tool"` are present, `temperature > 0.8`, chaos mode is active, or `X-Tomato-Cache: bypass` is sent.
5. **High similarity threshold + strict L1 cap**: Default cosine threshold **`0.92`** (per-team configurable up to `1.0`); in-memory L1 only mirrors near-exact matches (`≥ 0.999`) for max **5s**.
6. **Strict TTL + invalidation**: Every query enforces `AND expires_at > NOW()` (per-team TTL, default `3600s`) plus `DELETE /api/cache`.
7. **PII-redacted before caching**: Redaction runs prior to lookup/insert so raw customer PII is never stored or replayed.

### 6.4 What Breaks First at 10× Traffic (~500 Concurrent Streams / ~2,000 req/s)
1. **First — CPU-bound local ONNX embeddings (`fastembed`) inside Gateway workers on cache misses**: Even at 50 streams, pure hot path p95 is **28.23 ms** vs **48.13 ms** with semantic cache enabled. At 10× misses, ONNX CPU thread contention saturates Gateway workers first.
   - *Mitigation*: Extract embeddings into a horizontally-scaled GPU/ONNX service (e.g., Text Embeddings Inference) with a strict 20–25 ms fail-open timeout to cache miss.
2. **Second — Single PostgreSQL node (`pgvector` HNSW + `traces` inserts + `percentile_cont` dashboard scans + per-request `spent_inr` writes)**:
   - *Mitigation*: Point `trace-worker` at ClickHouse (or daily-partitioned Postgres + read replica), offload `semantic_cache` to sharded Qdrant, and batch-flush `teams.spent_inr` from Redis periodically instead of per request.
3. **Third — Upstream LLM provider RPM/TPM quotas & process-local caches**: Provider `429`s trigger faster failovers (mitigate with multi-key provider pools), and process-local `_GEMINI_TOOL_EXTRA_CACHE` should move to short-TTL Redis when scaling Gateway horizontally across pods.
4. **Fourth — `trace-worker` consumer lag**: Redis Streams absorb traffic spikes without degrading Gateway latency; scale horizontally by adding replicas to the existing `trace-workers` consumer group.
