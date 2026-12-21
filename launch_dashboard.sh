#!/usr/bin/env bash
set -euo pipefail

# One-command launcher for the Inkling-Duplex live WebSocket dashboard.
# Override any variable via environment:
#   INK_MODEL=/path/to/inkling2-mini-unbound-v3.1 ./launch_dashboard.sh

export CUDA_DEVICE_ORDER=PCI_BUS_ID
BRAIN_GPUS="${BRAIN_GPUS:-0,1}"
SENSORY_GPU="${SENSORY_GPU:-2}"
BRAIN_PYTHON="${BRAIN_PYTHON:-python3}"
SENSORY_PYTHON="${SENSORY_PYTHON:-python3}"
export INK_MODEL="${INK_MODEL:-/mnt/models/inkling2-mini-unbound-v3.1}"
export BRAIN_URL="${BRAIN_URL:-http://127.0.0.1:8781}"
PORT="${PORT:-8780}"

echo "Starting Frozen Inkling Brain Worker on GPUs ${BRAIN_GPUS} (INK_MODEL=${INK_MODEL})..."
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="${BRAIN_GPUS}" \
  "${BRAIN_PYTHON}" -u -m inkling_duplex.duplex_brain_worker > /tmp/duplex_brain.log 2>&1 &
BRAIN_PID=$!

trap 'echo "Stopping servers..."; kill ${BRAIN_PID} ${SERVER_PID:-} 2>/dev/null || true' EXIT INT TERM

for _ in $(seq 1 60); do
  if curl -sf "${BRAIN_URL}/health" > /dev/null 2>&1; then
    echo "Brain Worker READY at ${BRAIN_URL}"
    break
  fi
  sleep 2
done

echo "Starting Modular Sensory & Dashboard Server on GPU ${SENSORY_GPU} (port ${PORT})..."
CUDA_VISIBLE_DEVICES="${SENSORY_GPU}" \
  "${SENSORY_PYTHON}" -u -m inkling_duplex.duplex_server &
SERVER_PID=$!

echo "Open http://localhost:${PORT} in your browser (Ctrl+C to stop)."
wait "${SERVER_PID}"
