import uuid
from datetime import UTC, datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


# ==========================================
# Control Plane: Teams & API Keys
# ==========================================


class Team(Base):
    __tablename__ = "teams"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    name: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    routing_policy: Mapped[str] = mapped_column(String(32), default="cheapest", nullable=False)
    budget_inr: Mapped[float] = mapped_column(Float, default=500.0, nullable=False)
    spent_inr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    token_budget: Mapped[int] = mapped_column(BigInteger, default=10_000_000, nullable=False)
    tokens_used: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    blocked_topics: Mapped[list[str]] = mapped_column(JSONB, default=list, nullable=False)

    # Per-team semantic cache settings
    cache_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    cache_similarity_threshold: Mapped[float] = mapped_column(Float, default=0.92, nullable=False)
    cache_ttl_seconds: Mapped[int] = mapped_column(Integer, default=3600, nullable=False)

    # Per-team shadow traffic settings (G3)
    shadow_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    shadow_sample_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    shadow_provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    shadow_model: Mapped[str | None] = mapped_column(String(128), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    api_keys: Mapped[list["APIKey"]] = relationship(
        back_populates="team", cascade="all, delete-orphan"
    )


class APIKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    team_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("teams.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(128), default="default", nullable=False)
    key_prefix: Mapped[str] = mapped_column(String(24), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    rpm_limit: Mapped[int] = mapped_column(Integer, default=60, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    team: Mapped[Team] = relationship(back_populates="api_keys")


# ==========================================
# Semantic Cache (M4 - pgvector)
# ==========================================


class SemanticCacheEntry(Base):
    __tablename__ = "semantic_cache"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    team_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    model_bucket: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[Any] = mapped_column(Vector(384), nullable=False)
    response_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    hit_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )

    __table_args__ = (
        Index("ix_semantic_cache_team_bucket_exp", "team_id", "model_bucket", "expires_at"),
    )


# ==========================================
# Observability Trace Store (M7)
# ==========================================


class TraceRecord(Base):
    __tablename__ = "traces"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    trace_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False, index=True
    )
    team_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    api_key_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    route: Mapped[str] = mapped_column(String(128), default="/v1/chat/completions")
    routing_policy: Mapped[str] = mapped_column(String(32), default="cheapest")
    requested_model: Mapped[str] = mapped_column(String(128), default="auto")
    resolved_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    provider: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)

    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cost_inr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    provider_latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    gateway_overhead_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    status_code: Mapped[int] = mapped_column(Integer, default=200, nullable=False, index=True)
    error_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    is_stream: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    cache_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    fallback_used: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    failed_providers: Mapped[list[str]] = mapped_column(JSONB, default=list, nullable=False)

    pii_redacted_types: Mapped[list[str]] = mapped_column(JSONB, default=list, nullable=False)
    guardrail_blocked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    blocked_topic: Mapped[str | None] = mapped_column(String(128), nullable=True)
    repair_retry_used: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    repair_succeeded: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    prompt_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    prompt_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_shadow: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    ab_experiment_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    ab_variant: Mapped[str | None] = mapped_column(String(32), nullable=True)

    request_preview: Mapped[str | None] = mapped_column(Text, nullable=True)
    response_preview: Mapped[str | None] = mapped_column(Text, nullable=True)
    tool_calls_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    __table_args__ = (
        Index("ix_traces_team_created", "team_id", "created_at"),
        Index("ix_traces_provider_created", "provider", "created_at"),
    )


# ==========================================
# Prompt Registry & Evals (M6)
# ==========================================


class Prompt(Base):
    __tablename__ = "prompts"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    name: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    live_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    versions: Mapped[list["PromptVersion"]] = relationship(
        back_populates="prompt",
        cascade="all, delete-orphan",
        order_by="PromptVersion.version",
    )


class PromptVersion(Base):
    __tablename__ = "prompt_versions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    prompt_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("prompts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    template: Mapped[str] = mapped_column(Text, nullable=False)
    variables: Mapped[list[str]] = mapped_column(JSONB, default=list, nullable=False)
    recommended_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    changelog: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    prompt: Mapped[Prompt] = relationship(back_populates="versions")

    __table_args__ = (
        UniqueConstraint("prompt_id", "version", name="uq_prompt_version"),
    )


class EvalDataset(Base):
    __tablename__ = "eval_datasets"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    name: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    items: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    dataset_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("eval_datasets.id", ondelete="CASCADE"), nullable=False
    )
    prompt_name: Mapped[str] = mapped_column(String(128), nullable=False)
    versions: Mapped[list[int]] = mapped_column(JSONB, default=list, nullable=False)
    models: Mapped[list[dict[str, str]]] = mapped_column(JSONB, default=list, nullable=False)
    team_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False, index=True)
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class EvalResult(Base):
    __tablename__ = "eval_results"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("eval_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    item_index: Mapped[int] = mapped_column(Integer, nullable=False)
    prompt_version: Mapped[int] = mapped_column(Integer, nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    rendered_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    actual_output: Mapped[str] = mapped_column(Text, default="", nullable=False)
    expected_output: Mapped[str] = mapped_column(Text, default="", nullable=False)
    accuracy_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    passed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    cost_inr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# ==========================================
# Shadow Traffic Comparison (G3)
# ==========================================


class ShadowComparison(Base):
    __tablename__ = "shadow_comparisons"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    trace_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    team_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    primary_provider: Mapped[str] = mapped_column(String(64), nullable=False)
    primary_model: Mapped[str] = mapped_column(String(128), nullable=False)
    primary_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    primary_cost_inr: Mapped[float] = mapped_column(Float, nullable=False)
    primary_status_code: Mapped[int] = mapped_column(Integer, nullable=False)

    shadow_provider: Mapped[str] = mapped_column(String(64), nullable=False)
    shadow_model: Mapped[str] = mapped_column(String(128), nullable=False)
    shadow_latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    shadow_cost_inr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    shadow_status_code: Mapped[int] = mapped_column(Integer, default=200, nullable=False)

    semantic_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_delta_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    cost_delta_inr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    primary_preview: Mapped[str | None] = mapped_column(Text, nullable=True)
    shadow_preview: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


# ==========================================
# Reference App: Mock Orders DB (M8)
# ==========================================


class MockCustomer(Base):
    __tablename__ = "mock_customers"

    customer_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    email: Mapped[str] = mapped_column(String(128), nullable=False)
    phone: Mapped[str] = mapped_column(String(32), nullable=False)
    tier: Mapped[str] = mapped_column(String(32), default="standard", nullable=False)
    total_orders: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    past_refund_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    trust_score: Mapped[float] = mapped_column(Float, default=0.9, nullable=False)


class MockOrder(Base):
    __tablename__ = "mock_orders"

    order_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    customer_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("mock_customers.customer_id", ondelete="CASCADE"), nullable=False
    )
    restaurant_name: Mapped[str] = mapped_column(String(128), nullable=False)
    items: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list, nullable=False)
    total_inr: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="delivered", nullable=False)
    ordered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    promised_delivery_mins: Mapped[int] = mapped_column(Integer, default=35, nullable=False)
    actual_delivery_mins: Mapped[int] = mapped_column(Integer, default=35, nullable=False)
    delivery_notes: Mapped[str] = mapped_column(Text, default="", nullable=False)


class MockRefund(Base):
    __tablename__ = "mock_refunds"

    refund_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    order_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("mock_orders.order_id", ondelete="CASCADE"), nullable=False
    )
    customer_id: Mapped[str] = mapped_column(String(64), nullable=False)
    amount_inr: Mapped[float] = mapped_column(Float, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="approved", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# ==========================================
# Bonus: A/B Routing Experiments
# ==========================================


class ABExperiment(Base):
    __tablename__ = "ab_experiments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    name: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    team_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    variant_a_name: Mapped[str] = mapped_column(String(32), default="control", nullable=False)
    variant_a_provider: Mapped[str] = mapped_column(String(64), nullable=False)
    variant_a_model: Mapped[str] = mapped_column(String(128), nullable=False)

    variant_b_name: Mapped[str] = mapped_column(String(32), default="treatment", nullable=False)
    variant_b_provider: Mapped[str] = mapped_column(String(64), nullable=False)
    variant_b_model: Mapped[str] = mapped_column(String(128), nullable=False)

    traffic_split_b: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    sticky_by_user: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )
