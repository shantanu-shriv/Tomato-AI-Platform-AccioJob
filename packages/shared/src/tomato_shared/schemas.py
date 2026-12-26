from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# ==========================================
# OpenAI-Compatible Chat Completions Schemas
# ==========================================


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    messages: list[ChatMessage]
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    stop: str | list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    user: str | None = None


class ChatCompletionUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class OpenAIErrorDetail(BaseModel):
    message: str
    type: str
    param: str | None = None
    code: str | None = None


class OpenAIErrorResponse(BaseModel):
    error: OpenAIErrorDetail


# ==========================================
# Automated Grading Eval Hook Schemas
# ==========================================


class EvalTeamCreateRequest(BaseModel):
    rpm: int | None = Field(default=60, ge=1)
    budget_inr: float | None = Field(default=500.0, ge=0.0)
    blocked_topics: list[str] | None = Field(default_factory=list)
    routing_policy: Literal["cheapest", "fastest", "best_quality"] | None = "cheapest"


class EvalTeamCreateResponse(BaseModel):
    api_key: str
    team_id: str


class EvalProvidersResponse(BaseModel):
    providers: list[str]


# ==========================================
# Hot-Path Auth / Team Policy Context
# ==========================================


class KeyAuthContext(BaseModel):
    api_key_id: str
    team_id: str
    team_name: str
    is_active: bool = True
    rpm_limit: int = 60
    budget_inr: float = 500.0
    token_budget: int = 10_000_000
    routing_policy: str = "cheapest"
    blocked_topics: list[str] = Field(default_factory=list)
    cache_enabled: bool = True
    cache_similarity_threshold: float = 0.92
    cache_ttl_seconds: int = 3600
    shadow_enabled: bool = False
    shadow_sample_rate: float = 0.0
    shadow_provider: str | None = None
    shadow_model: str | None = None


# ==========================================
# Async Pipeline Event Schemas
# ==========================================


class TraceEvent(BaseModel):
    trace_id: str
    request_id: str
    created_at: datetime
    team_id: str
    api_key_id: str | None = None
    route: str = "/v1/chat/completions"
    routing_policy: str = "cheapest"
    requested_model: str = "auto"
    resolved_model: str | None = None
    provider: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_inr: float = 0.0
    latency_ms: float = 0.0
    provider_latency_ms: float = 0.0
    gateway_overhead_ms: float = 0.0
    status_code: int = 200
    error_type: str | None = None
    error_message: str | None = None
    is_stream: bool = False
    cache_hit: bool = False
    cache_similarity: float | None = None
    fallback_used: bool = False
    failed_providers: list[str] = Field(default_factory=list)
    pii_redacted_types: list[str] = Field(default_factory=list)
    guardrail_blocked: bool = False
    blocked_topic: str | None = None
    repair_retry_used: bool = False
    repair_succeeded: bool | None = None
    prompt_name: str | None = None
    prompt_version: int | None = None
    is_shadow: bool = False
    ab_experiment_id: str | None = None
    ab_variant: str | None = None
    request_preview: str | None = None
    response_preview: str | None = None
    tool_calls_count: int = 0


class ShadowJobEvent(BaseModel):
    trace_id: str
    team_id: str
    primary_provider: str
    primary_model: str
    primary_latency_ms: float
    primary_cost_inr: float
    primary_response_text: str
    primary_status_code: int
    shadow_provider: str
    shadow_model: str
    redacted_messages: list[dict[str, Any]]
    temperature: float | None = None
    max_tokens: int | None = None
    response_format: dict[str, Any] | None = None


class EvalJobEvent(BaseModel):
    run_id: str


class ActiveABExperiment(BaseModel):
    id: str
    name: str
    team_id: str | None = None
    variant_a_name: str = "control"
    variant_a_provider: str
    variant_a_model: str
    variant_b_name: str = "treatment"
    variant_b_provider: str
    variant_b_model: str
    traffic_split_b: float = 0.5
    sticky_by_user: bool = True
