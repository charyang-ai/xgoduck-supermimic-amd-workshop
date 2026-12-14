#!/usr/bin/env bash
# Launch JupyterLab for XgoDuck SuperMimic Workshop with ROCm + Warp + OSMesa preconfigured.
# Defaults to GPU 0 (HIP_VISIBLE_DEVICES=0) and binds to 127.0.0.1:8899 for secure SSH port-forwarding.
set -euo pipefail

WORKSHOP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${WORKSHOP_DIR}"

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XGO_HIP_GRAPHS=0
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"

if [[ -f /opt/rocm/lib/libamdhip64.so ]]; then
  export LD_PRELOAD="/opt/rocm/lib/libamdhip64.so${LD_PRELOAD:+:$LD_PRELOAD}"
  export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-${WORKSHOP_DIR}/.warp-cache}"

PORT="${JUPYTER_PORT:-8899}"
HOST="${JUPYTER_IP:-127.0.0.1}"

exec python -m jupyterlab \
  --ip="${HOST}" \
  --port="${PORT}" \
  --no-browser \
  --allow-root \
  --ServerApp.root_dir="${WORKSHOP_DIR}"
