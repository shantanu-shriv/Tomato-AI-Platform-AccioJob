from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Environment
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Automated grading eval hooks
    enable_eval_hooks: bool = Field(default=True, alias="ENABLE_EVAL_HOOKS")

    # Infrastructure
    database_url: str = Field(
        default="postgresql+asyncpg://tomato:tomato@localhost:5432/tomato_ai",
        alias="DATABASE_URL",
    )
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")

    # LLM Provider credentials & base URLs
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1", alias="GROQ_BASE_URL"
    )

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai",
        alias="GEMINI_BASE_URL",
    )

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1", alias="OPENAI_BASE_URL"
    )

    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    anthropic_base_url: str = Field(
        default="https://api.anthropic.com", alias="ANTHROPIC_BASE_URL"
    )

    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1", alias="OPENROUTER_BASE_URL"
    )

    enable_mock_provider: bool = Field(default=False, alias="ENABLE_MOCK_PROVIDER")

    # Pricing & currency
    usd_to_inr_rate: float = Field(default=85.0, alias="USD_TO_INR_RATE")

    # Resilience & Circuit Breaker
    provider_timeout_seconds: float = Field(
        default=30.0, alias="PROVIDER_TIMEOUT_SECONDS"
    )
    provider_total_timeout_seconds: float = Field(
        default=45.0, alias="PROVIDER_TOTAL_TIMEOUT_SECONDS"
    )
    provider_max_retries: int = Field(default=2, alias="PROVIDER_MAX_RETRIES")
    cb_failure_threshold: int = Field(default=5, alias="CB_FAILURE_THRESHOLD")
    cb_recovery_timeout_seconds: int = Field(
        default=30, alias="CB_RECOVERY_TIMEOUT_SECONDS"
    )

    # Semantic Cache
    semantic_cache_enabled: bool = Field(default=True, alias="SEMANTIC_CACHE_ENABLED")
    semantic_cache_default_threshold: float = Field(
        default=0.92, alias="SEMANTIC_CACHE_DEFAULT_THRESHOLD"
    )
    semantic_cache_default_ttl_seconds: int = Field(
        default=3600, alias="SEMANTIC_CACHE_DEFAULT_TTL_SECONDS"
    )
    semantic_cache_lookup_timeout_ms: float = Field(
        default=300.0, alias="SEMANTIC_CACHE_LOOKUP_TIMEOUT_MS"
    )
    embedding_model_name: str = Field(
        default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL_NAME"
    )

    # Inter-service URLs
    gateway_url: str = Field(default="http://gateway:8000", alias="GATEWAY_URL")
    control_plane_url: str = Field(
        default="http://control-plane:8001", alias="CONTROL_PLANE_URL"
    )
    refund_agent_url: str = Field(
        default="http://refund-agent:8002", alias="REFUND_AGENT_URL"
    )

    def configured_providers(self) -> list[str]:
        """Return canonical provider names enabled by current environment config."""
        providers: list[str] = []
        if self.groq_api_key.strip():
            providers.append("groq")
        if self.gemini_api_key.strip():
            providers.append("gemini")
        if self.openai_api_key.strip():
            providers.append("openai")
        if self.anthropic_api_key.strip():
            providers.append("anthropic")
        if self.openrouter_api_key.strip():
            providers.append("openrouter")
        if self.enable_mock_provider:
            providers.append("mock")
        return providers


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
