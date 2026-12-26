# Single-container deployment image for Hugging Face Spaces (Docker SDK, port 7860, UID 1000)
# Runs PostgreSQL 16 + pgvector, Redis 7, Gateway, Control Plane, trace-worker,
# eval-worker, Refund Agent, MCP Server, and Nginx Admin UI edge proxy.

FROM pgvector/pgvector:pg16

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/app/.python \
    UV_CACHE_DIR=/tmp/uv-cache \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    HF_HOME=/app/.cache/huggingface \
    HOME=/home/user

# Install Nginx, Redis 7, and utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    nginx \
    redis-server \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install uv binary for fast reproducible Python 3.12 environment setup
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Create Hugging Face standard non-root user (UID 1000)
RUN id -u 1000 >/dev/null 2>&1 || useradd -m -u 1000 -s /bin/bash user

WORKDIR /app

# Copy workspace manifests first for Docker layer caching
COPY pyproject.toml uv.lock* .python-version ./
COPY packages/shared/pyproject.toml packages/shared/pyproject.toml
COPY services/gateway/pyproject.toml services/gateway/pyproject.toml
COPY services/control-plane/pyproject.toml services/control-plane/pyproject.toml
COPY services/trace-worker/pyproject.toml services/trace-worker/pyproject.toml
COPY services/eval-worker/pyproject.toml services/eval-worker/pyproject.toml
COPY services/refund-agent/pyproject.toml services/refund-agent/pyproject.toml
COPY services/mcp-server/pyproject.toml services/mcp-server/pyproject.toml

# Copy application source
COPY packages ./packages
COPY services ./services
COPY scripts ./scripts
COPY infra/hf ./infra/hf

# Normalize LF line endings on entrypoint and prepare writable paths for UID 1000
RUN sed -i 's/\r$//' /app/infra/hf/entrypoint.sh \
    && chmod +x /app/infra/hf/entrypoint.sh \
    && mkdir -p /app/.cache/fastembed /app/.cache/huggingface /app/.python /home/user/pgdata /tmp/uv-cache \
    && chown -R 1000:1000 /app /home/user /tmp/uv-cache /var/log/nginx /var/lib/nginx

USER 1000

# Install Python 3.12 + workspace dependencies and pre-download local ONNX embedding model
RUN uv sync --no-dev --python 3.12 \
    && /app/.venv/bin/python -c "from tomato_shared.embeddings import warm_embedding_model; warm_embedding_model()" \
    && rm -rf /tmp/uv-cache

ENV PATH="/usr/lib/postgresql/16/bin:/app/.venv/bin:$PATH"

EXPOSE 7860

CMD ["/app/infra/hf/entrypoint.sh"]
