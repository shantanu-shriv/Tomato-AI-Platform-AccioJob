FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Copy workspace manifests first for dependency layer caching
COPY pyproject.toml uv.lock* ./
COPY packages/shared/pyproject.toml packages/shared/pyproject.toml
COPY services/gateway/pyproject.toml services/gateway/pyproject.toml
COPY services/control-plane/pyproject.toml services/control-plane/pyproject.toml
COPY services/trace-worker/pyproject.toml services/trace-worker/pyproject.toml
COPY services/eval-worker/pyproject.toml services/eval-worker/pyproject.toml
COPY services/refund-agent/pyproject.toml services/refund-agent/pyproject.toml
COPY services/mcp-server/pyproject.toml services/mcp-server/pyproject.toml

# Copy source code
COPY packages ./packages
COPY services ./services
COPY scripts ./scripts

RUN uv sync --no-dev

ENV PATH="/app/.venv/bin:$PATH"
