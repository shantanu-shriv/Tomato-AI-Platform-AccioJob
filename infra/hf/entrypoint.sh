#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/lib/postgresql/16/bin:/app/.venv/bin:$PATH"
export APP_ENV="${APP_ENV:-production}"
export ENABLE_EVAL_HOOKS="${ENABLE_EVAL_HOOKS:-true}"
export GATEWAY_URL="${GATEWAY_URL:-http://127.0.0.1:8000}"
export CONTROL_PLANE_URL="${CONTROL_PLANE_URL:-http://127.0.0.1:8001}"
export REFUND_AGENT_URL="${REFUND_AGENT_URL:-http://127.0.0.1:8002}"

mkdir -p /tmp/nginx_client_temp /tmp/nginx_proxy_temp /tmp/nginx_fastcgi_temp \
         /tmp/nginx_uwsgi_temp /tmp/nginx_scgi_temp /tmp/redis-data

PIDS=()
cleanup() {
    echo "[hf-entrypoint] Shutting down services..."
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    if [ -n "${PGDATA:-}" ] && [ -f "${PGDATA}/postmaster.pid" ]; then
        pg_ctl -D "$PGDATA" -m fast stop || true
    fi
    redis-cli -h 127.0.0.1 -p 6379 shutdown nosave 2>/dev/null || true
    exit 0
}
trap cleanup SIGTERM SIGINT

# 1. Start embedded Redis 7 unless an external REDIS_URL is configured
if [ -z "${REDIS_URL:-}" ]; then
    export REDIS_URL="redis://127.0.0.1:6379/0"
    echo "[hf-entrypoint] Starting embedded Redis 7 on 127.0.0.1:6379..."
    redis-server \
        --bind 127.0.0.1 \
        --port 6379 \
        --dir /tmp/redis-data \
        --save "" \
        --appendonly no \
        --maxmemory-policy noeviction \
        --daemonize yes
    for _ in $(seq 1 30); do
        if redis-cli -h 127.0.0.1 -p 6379 ping | grep -q PONG; then
            break
        fi
        sleep 0.5
    done
fi

# 2. Start embedded PostgreSQL 16 + pgvector unless an external DATABASE_URL is configured
if [ -z "${DATABASE_URL:-}" ]; then
    if [ -d "/data" ] && [ -w "/data" ]; then
        export PGDATA="/data/pgdata"
    else
        export PGDATA="/home/user/pgdata"
    fi
    export DATABASE_URL="postgresql+asyncpg://tomato:tomato@127.0.0.1:5432/tomato_ai"

    if [ ! -s "$PGDATA/PG_VERSION" ]; then
        echo "[hf-entrypoint] Initializing PostgreSQL 16 + pgvector in $PGDATA..."
        mkdir -p "$PGDATA"
        chmod 700 "$PGDATA"
        initdb -D "$PGDATA" -A trust -U user --encoding=UTF8 --locale=C.UTF-8
        {
            echo "listen_addresses = '127.0.0.1'"
            echo "port = 5432"
            echo "unix_socket_directories = '/tmp'"
            echo "shared_buffers = 256MB"
            echo "max_connections = 120"
        } >> "$PGDATA/postgresql.conf"

        pg_ctl -D "$PGDATA" -o "-k /tmp" -w start
        psql -h /tmp -U user -d postgres -c "CREATE ROLE tomato WITH LOGIN SUPERUSER PASSWORD 'tomato';"
        psql -h /tmp -U user -d postgres -c "CREATE DATABASE tomato_ai OWNER tomato;"
        psql -h /tmp -U user -d tomato_ai -c "CREATE EXTENSION IF NOT EXISTS vector;"
    else
        echo "[hf-entrypoint] Starting existing PostgreSQL 16 cluster in $PGDATA..."
        rm -f "$PGDATA/postmaster.pid"
        pg_ctl -D "$PGDATA" -o "-k /tmp" -w start
        psql -h /tmp -U user -d tomato_ai -c "CREATE EXTENSION IF NOT EXISTS vector;" || true
    fi
fi

# 3. Initialize tables and idempotently seed demo teams, prompts, eval dataset & mock orders
echo "[hf-entrypoint] Seeding database (idempotent)..."
python /app/scripts/seed.py

# 4. Launch backend microservices with lightweight auto-restart supervision
run_supervised() {
    local svc_name="$1"
    shift
    (
        trap 'exit 0' SIGTERM SIGINT
        while true; do
            "$@"
            local rc=$?
            echo "[hf-entrypoint] Service '${svc_name}' exited with code ${rc}; restarting in 2s..." >&2
            sleep 2
        done
    ) &
    PIDS+=($!)
}

echo "[hf-entrypoint] Starting supervised Gateway (:8000), Control Plane (:8001), Workers, Refund Agent (:8002), MCP Server (:8003)..."
run_supervised "gateway" uvicorn tomato_gateway.main:app --host 127.0.0.1 --port 8000 --workers 2 --loop uvloop --http httptools
run_supervised "control-plane" uvicorn tomato_control_plane.main:app --host 127.0.0.1 --port 8001 --loop uvloop --http httptools
run_supervised "trace-worker" python -m tomato_trace_worker.main
run_supervised "eval-worker" python -m tomato_eval_worker.main
run_supervised "refund-agent" uvicorn tomato_refund_agent.main:app --host 127.0.0.1 --port 8002 --loop uvloop --http httptools
run_supervised "mcp-server" python -m tomato_mcp_server.server --transport streamable-http --host 127.0.0.1 --port 8003

# 5. Wait for Gateway and Control Plane health before opening public port 7860
for _ in $(seq 1 60); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null && curl -sf http://127.0.0.1:8001/health >/dev/null; then
        echo "[hf-entrypoint] Gateway and Control Plane are healthy!"
        break
    fi
    sleep 1
done

echo "[hf-entrypoint] Starting Nginx edge proxy on 0.0.0.0:7860..."
exec nginx -c /app/infra/hf/nginx.hf.conf -g "daemon off;"
