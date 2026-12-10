#!/usr/bin/env bash
# Launch QT 3.14 OpenAI-Compatible Multi-LoRA Serving Server on DGX Spark (gx10-codex)
set -euo pipefail

QT_ROOT="${QT_ROOT:-$HOME/qt314}"
PYTHON="${PYTHON:-$HOME/theta/.venv/bin/python}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8314}"
LOG_FILE="${LOG_FILE:-$QT_ROOT/results/serving_server.log}"
PID_FILE="${PID_FILE:-$QT_ROOT/results/serving_server.pid}"

mkdir -p "$(dirname "$LOG_FILE")"
cd "$QT_ROOT"

if [ -f "$PID_FILE" ]; then
  OLD_PID=$(cat "$PID_FILE" || true)
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "Stopping previous QT 3.14 server PID=$OLD_PID"
    kill "$OLD_PID" || true
    sleep 2
  fi
fi

export PYTHONPATH="$QT_ROOT:$QT_ROOT/pillar3_pie_routing:${PYTHONPATH:-}"
nohup "$PYTHON" -m serving.server \
  --host "$HOST" \
  --port "$PORT" \
  --routing-dir "$QT_ROOT/results/pillar3_routing" \
  --dynamic-t2l-dir "$QT_ROOT/results/serving_dynamic_adapters" \
  --unified-report "$QT_ROOT/results/unified_router/unified_router_report.json" \
  > "$LOG_FILE" 2>&1 < /dev/null &

echo $! > "$PID_FILE"
echo "Launched QT 3.14 server PID=$(cat "$PID_FILE") on http://${HOST}:${PORT} (log: $LOG_FILE)"
