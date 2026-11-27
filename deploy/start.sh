#!/bin/sh
set -eu

api_port="${API_PORT:-8000}"
port="${PORT:-7860}"

uvicorn src.tvs.api.main:app --host 127.0.0.1 --port "$api_port" &
api_pid=$!

cleanup() {
  kill "$api_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

exec streamlit run dashboard/app.py \
  --server.address 0.0.0.0 \
  --server.port "$port"
