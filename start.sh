#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
if [[ -f "$DIR/.env" ]]; then
  set -a; source "$DIR/.env"; set +a
fi

# Model path and server configuration (override via env vars or CLI flags)
_DEFAULT_MODEL="$HOME/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw"
if [[ ! -d "$_DEFAULT_MODEL" && -d "$HOME/models/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw" ]]; then
    _DEFAULT_MODEL="$HOME/models/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw"
fi
export MODEL_DIR="${QWEN38_MODEL_DIR:-${MODEL_DIR:-$_DEFAULT_MODEL}}"
export QWEN38_MODEL_DIR="$MODEL_DIR"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8114}"
MAX_CTX="${MAX_CTX:-262144}"
if [[ -z "${MAX_CONCURRENT:-}" ]]; then
    _MEM_GB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 137438953472) / 1073741824 ))
    if (( _MEM_GB >= 256 )); then MAX_CONCURRENT=64; elif (( _MEM_GB >= 96 )); then MAX_CONCURRENT=32; else MAX_CONCURRENT=16; fi
fi
MTP_DEPTH="${MTP_DEPTH:-3}"
BATCH_K="${BATCH_K:-3}"
USE_PY="${USE_PY:-0}"

LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
PIDFILE="${PIDFILE:-$LOG_DIR/server-${PORT}.pid}"
LOGFILE="${LOGFILE:-$LOG_DIR/server-${PORT}.log}"

usage() {
    cat <<EOF
Usage: $0 {start|stop|restart|status|run|--help} [extra server flags...]

Environment variables:
  MODEL_DIR / QWEN38_MODEL_DIR  Path to model weights (default: \$HOME/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw)
  HOST                          Bind host (default: 0.0.0.0)
  PORT                          Bind port (default: 8114)
  MAX_CTX                       Max context per slot (default: 262144)
  MAX_CONCURRENT                Max concurrent slots (default: 16)
  MTP_DEPTH                     Single-stream MTP depth (default: 3)
  BATCH_K                       Concurrent batch MTP depth (default: 3)
  USE_PY                        Set to 1 to run legacy Python server.py instead of native C++20 qwen38-http
  QWEN38_NO_PLE_WARMUP          Set to 1 to disable background PLE mmap warmup
EOF
}

ensure_env() {
    if [[ ! -d "$DIR/.venv" ]]; then
        uv sync
    fi
    if [[ ! -f "$DIR/build/qwen38.metallib" ]] && xcrun -sdk macosx --find metal >/dev/null 2>&1; then
        make -j4 metallib
    fi
    if [[ ! -f "$DIR/build/qwen38-http" || ! -f "$DIR/build/libqwen38_metal.dylib" ]]; then
        make -j4 all
    fi
}

launch_cmd() {
    if [[ "$USE_PY" == "1" ]]; then
        "$DIR/.venv/bin/python" "$DIR/server.py" \
            --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" "$@"
    else
        "$DIR/build/qwen38-http" \
            --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" \
            --max-concurrent "$MAX_CONCURRENT" --mtp-depth "$MTP_DEPTH" --batch-k "$BATCH_K" \
            --repo-dir "$DIR" "$@"
    fi
}

cmd_start() {
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo "qwen38-flash-next-metal already running (pid $(cat "$PIDFILE"))"
        exit 0
    fi
    ensure_env
    if [[ "$USE_PY" == "1" ]]; then
        nohup caffeinate -dims "$DIR/.venv/bin/python" "$DIR/server.py" \
            --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" "$@" \
            > "$LOGFILE" 2>&1 &
    else
        nohup caffeinate -dims "$DIR/build/qwen38-http" \
            --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" \
            --max-concurrent "$MAX_CONCURRENT" --mtp-depth "$MTP_DEPTH" --batch-k "$BATCH_K" \
            --repo-dir "$DIR" "$@" \
            > "$LOGFILE" 2>&1 &
    fi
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
    pkill -f "$DIR/build/qwen38-http" 2>/dev/null || true
    pkill -f "$DIR/tokenizer_helper.py" 2>/dev/null || true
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
        if [[ "$USE_PY" == "1" ]]; then
            exec "$DIR/.venv/bin/python" "$DIR/server.py" \
                --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" "$@"
        else
            exec "$DIR/build/qwen38-http" \
                --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" \
                --max-concurrent "$MAX_CONCURRENT" --mtp-depth "$MTP_DEPTH" --batch-k "$BATCH_K" \
                --repo-dir "$DIR" "$@"
        fi
        ;;
    *)
        ensure_env
        if [[ "$USE_PY" == "1" ]]; then
            exec "$DIR/.venv/bin/python" "$DIR/server.py" \
                --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" "$@"
        else
            exec "$DIR/build/qwen38-http" \
                --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" \
                --max-concurrent "$MAX_CONCURRENT" --mtp-depth "$MTP_DEPTH" --batch-k "$BATCH_K" \
                --repo-dir "$DIR" "$@"
        fi
        ;;
esac
