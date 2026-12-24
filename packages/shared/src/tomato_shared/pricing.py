from dataclasses import dataclass
from typing import Literal

RoutingPolicy = Literal["cheapest", "fastest", "best_quality"]


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model_id: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    quality_score: int  # 1..100
    baseline_latency_ms: float
    supports_tools: bool = True
    supports_streaming: bool = True
    supports_json_schema: bool = True

    @property
    def blended_usd_per_1m(self) -> float:
        """Weighted average cost (assumes ~3:1 input:output token ratio)."""
        return (self.input_usd_per_1m * 0.75) + (self.output_usd_per_1m * 0.25)

    def cost_inr(
        self, prompt_tokens: int, completion_tokens: int, usd_to_inr: float = 85.0
    ) -> float:
        input_usd = (max(prompt_tokens, 0) / 1_000_000.0) * self.input_usd_per_1m
        output_usd = (max(completion_tokens, 0) / 1_000_000.0) * self.output_usd_per_1m
        return round((input_usd + output_usd) * usd_to_inr, 6)


# Canonical model catalog across all supported providers.
MODEL_CATALOG: tuple[ModelSpec, ...] = (
    # --- Groq ---
    ModelSpec(
        provider="groq",
        model_id="llama-3.1-8b-instant",
        input_usd_per_1m=0.05,
        output_usd_per_1m=0.08,
        quality_score=74,
        baseline_latency_ms=180.0,
    ),
    ModelSpec(
        provider="groq",
        model_id="llama-3.3-70b-versatile",
        input_usd_per_1m=0.59,
        output_usd_per_1m=0.79,
        quality_score=88,
        baseline_latency_ms=340.0,
    ),
    # --- Google Gemini ---
    ModelSpec(
        provider="gemini",
        model_id="gemini-3.5-flash-lite",
        input_usd_per_1m=0.075,
        output_usd_per_1m=0.30,
        quality_score=84,
        baseline_latency_ms=320.0,
    ),
    ModelSpec(
        provider="gemini",
        model_id="gemini-3.5-flash",
        input_usd_per_1m=0.15,
        output_usd_per_1m=0.60,
        quality_score=92,
        baseline_latency_ms=520.0,
    ),
    # --- OpenAI ---
    ModelSpec(
        provider="openai",
        model_id="gpt-4o-mini",
        input_usd_per_1m=0.15,
        output_usd_per_1m=0.60,
        quality_score=86,
        baseline_latency_ms=450.0,
    ),
    ModelSpec(
        provider="openai",
        model_id="gpt-4o",
        input_usd_per_1m=2.50,
        output_usd_per_1m=10.00,
        quality_score=95,
        baseline_latency_ms=650.0,
    ),
    # --- Anthropic ---
    ModelSpec(
        provider="anthropic",
        model_id="claude-3-5-haiku-latest",
        input_usd_per_1m=0.80,
        output_usd_per_1m=4.00,
        quality_score=87,
        baseline_latency_ms=520.0,
    ),
    ModelSpec(
        provider="anthropic",
        model_id="claude-3-5-sonnet-latest",
        input_usd_per_1m=3.00,
        output_usd_per_1m=15.00,
        quality_score=96,
        baseline_latency_ms=780.0,
    ),
    # --- OpenRouter ---
    ModelSpec(
        provider="openrouter",
        model_id="liquid/lfm-3-1.7b:free",
        input_usd_per_1m=0.10,
        output_usd_per_1m=0.35,
        quality_score=79,
        baseline_latency_ms=380.0,
    ),
    ModelSpec(
        provider="openrouter",
        model_id="openrouter/free",
        input_usd_per_1m=0.12,
        output_usd_per_1m=0.40,
        quality_score=86,
        baseline_latency_ms=440.0,
    ),
    # --- Mock (for local CI & G2 overhead benchmark) ---
    ModelSpec(
        provider="mock",
        model_id="mock-fast",
        input_usd_per_1m=0.05,
        output_usd_per_1m=0.10,
        quality_score=75,
        baseline_latency_ms=5.0,
    ),
    ModelSpec(
        provider="mock",
        model_id="mock-smart",
        input_usd_per_1m=0.50,
        output_usd_per_1m=1.50,
        quality_score=92,
        baseline_latency_ms=10.0,
    ),
)

MODEL_BY_ID: dict[str, ModelSpec] = {spec.model_id: spec for spec in MODEL_CATALOG}
MODEL_BY_PROVIDER_AND_ID: dict[tuple[str, str], ModelSpec] = {
    (spec.provider, spec.model_id): spec for spec in MODEL_CATALOG
}


def find_model_spec(model_id: str, provider: str | None = None) -> ModelSpec | None:
    if provider is not None:
        exact = MODEL_BY_PROVIDER_AND_ID.get((provider, model_id))
        if exact:
            return exact
    return MODEL_BY_ID.get(model_id)


def calculate_cost_inr(
    provider: str,
    model_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    usd_to_inr: float = 85.0,
) -> float:
    spec = find_model_spec(model_id, provider)
    if spec is not None:
        return spec.cost_inr(prompt_tokens, completion_tokens, usd_to_inr)
    # Conservative default fallback pricing if an unknown model ID is returned
    input_usd = (max(prompt_tokens, 0) / 1_000_000.0) * 0.25
    output_usd = (max(completion_tokens, 0) / 1_000_000.0) * 1.00
    return round((input_usd + output_usd) * usd_to_inr, 6)


def rank_models_for_policy(
    policy: str,
    enabled_providers: list[str],
    live_latencies_ms: dict[str, float] | None = None,
    requested_model: str | None = None,
) -> list[ModelSpec]:
    """
    Build an ordered candidate chain across enabled providers.

    - If requested_model matches a known model on an enabled provider, put it first
      and follow with distinct-provider policy fallbacks.
    - If requested_model is unknown (e.g. 'auto'), select the best model per enabled
      provider according to the team's policy and rank providers accordingly.
    """
    enabled_set = set(enabled_providers)
    available = [m for m in MODEL_CATALOG if m.provider in enabled_set]
    if not available:
        return []

    latencies = live_latencies_ms or {}

    def latency_key(spec: ModelSpec) -> float:
        return latencies.get(spec.provider, spec.baseline_latency_ms)

    # Pick one primary model per provider matching the requested policy so fallback
    # immediately hops to a different provider rather than retrying a failing one.
    by_provider: dict[str, list[ModelSpec]] = {}
    for spec in available:
        by_provider.setdefault(spec.provider, []).append(spec)

    policy_norm = (policy or "cheapest").lower().strip()
    per_provider_best: list[ModelSpec] = []
    for specs in by_provider.values():
        if policy_norm == "best_quality":
            chosen = max(specs, key=lambda s: (s.quality_score, -s.blended_usd_per_1m))
        elif policy_norm == "fastest":
            chosen = min(specs, key=lambda s: (latency_key(s), s.blended_usd_per_1m))
        else:  # cheapest (default)
            chosen = min(specs, key=lambda s: (s.blended_usd_per_1m, -s.quality_score))
        per_provider_best.append(chosen)

    if policy_norm == "best_quality":
        ranked = sorted(
            per_provider_best,
            key=lambda s: (-s.quality_score, s.blended_usd_per_1m),
        )
    elif policy_norm == "fastest":
        ranked = sorted(
            per_provider_best,
            key=lambda s: (latency_key(s), s.blended_usd_per_1m),
        )
    else:
        ranked = sorted(
            per_provider_best,
            key=lambda s: (s.blended_usd_per_1m, -s.quality_score),
        )

    # Secondary models per provider appended AFTER the primary cross-provider chain
    # so cross-provider failover always happens first, while secondary models act as
    # a safety net when another provider is chaos-failed or down.
    primary_ids = {(s.provider, s.model_id) for s in ranked}
    secondaries = [s for s in available if (s.provider, s.model_id) not in primary_ids]
    ordered_secondaries = sorted(
        secondaries,
        key=lambda s: (
            next(
                (i for i, p in enumerate(ranked) if p.provider == s.provider),
                len(ranked),
            ),
            s.blended_usd_per_1m,
        ),
    )
    full_chain = [*ranked, *ordered_secondaries]

    # If caller specified a known model on an enabled provider, prioritize it first
    if requested_model and requested_model.lower() != "auto":
        exact = MODEL_BY_ID.get(requested_model)
        if exact and exact.provider in enabled_set:
            other_providers = [s for s in ranked if s.provider != exact.provider]
            same_provider_backup = [
                s for s in available if s.provider == exact.provider and s.model_id != exact.model_id
            ]
            other_secondaries = [
                s for s in ordered_secondaries if s.provider != exact.provider
            ]
            return [exact, *other_providers, *same_provider_backup, *other_secondaries]

    return full_chain
