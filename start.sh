#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

# Model path and server configuration (override via env vars or CLI flags)
export MODEL_DIR="${QWEN38_MODEL_DIR:-${MODEL_DIR:-$HOME/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw}}"
export QWEN38_MODEL_DIR="$MODEL_DIR"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8114}"
MAX_CTX="${MAX_CTX:-24576}"

LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
PIDFILE="${PIDFILE:-$LOG_DIR/server-${PORT}.pid}"
LOGFILE="${LOGFILE:-$LOG_DIR/server-${PORT}.log}"

usage() {
    cat <<EOF
Usage: $0 {start|stop|restart|status|run|--help} [extra server.py flags...]

Environment variables:
  MODEL_DIR / QWEN38_MODEL_DIR  Path to model weights (default: \$HOME/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw)
  HOST                          Bind host (default: 0.0.0.0)
  PORT                          Bind port (default: 8114)
  MAX_CTX                       Max context per slot (default: 24576)
  QWEN38_NO_PLE_WARMUP          Set to 1 to disable background PLE mmap warmup
EOF
}

ensure_env() {
    if [[ ! -d "$DIR/.venv" ]]; then
        uv sync
    fi
    if [[ ! -f "$DIR/build/libqwen38_metal.dylib" || ! -f "$DIR/build/qwen38.metallib" ]]; then
        make metallib && make all
    fi
}

cmd_start() {
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo "qwen38-flash-next-metal already running (pid $(cat "$PIDFILE"))"
        exit 0
    fi
    ensure_env
    nohup "$DIR/.venv/bin/python" "$DIR/server.py" \
        --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" "$@" \
        > "$LOGFILE" 2>&1 &
    echo $! > "$PIDFILE"
    for _ in $(seq 1 120); do
        if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            echo "qwen38-flash-next-metal ready on :${PORT} (pid $(cat "$PIDFILE"))"
            exit 0
        fi
        sleep 0.25
    done
    echo "qwen38-flash-next-metal failed to become healthy; check $LOGFILE" >&2
    exit 1
}

cmd_stop() {
    if [[ -f "$PIDFILE" ]]; then
        PID="$(cat "$PIDFILE")"
        kill "$PID" 2>/dev/null || true
        for _ in $(seq 1 20); do
            kill -0 "$PID" 2>/dev/null || break
            sleep 0.1
        done
        kill -9 "$PID" 2>/dev/null || true
        rm -f "$PIDFILE"
    fi
    pkill -f "$DIR/server.py" 2>/dev/null || true
}

case "${1:-run}" in
    -h|--help|help)
        usage
        ;;
    start)
        shift || true
        cmd_start "$@"
        ;;
    stop)
        cmd_stop
        ;;
    restart)
        shift || true
        cmd_stop
        cmd_start "$@"
        ;;
    status)
        lsof -nP -iTCP:"$PORT" -sTCP:LISTEN || exit 1
        ;;
    run)
        shift || true
        ensure_env
        exec "$DIR/.venv/bin/python" "$DIR/server.py" \
            --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" "$@"
        ;;
    *)
        ensure_env
        exec "$DIR/.venv/bin/python" "$DIR/server.py" \
            --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" "$@"
        ;;
esac
