#!/usr/bin/env bash
# One-command ROCm environment setup for XgoDuck SuperMimic Hands-On Workshop.
# Run inside an AMD ROCm + PyTorch environment (e.g. rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.10.0).
set -euo pipefail

WORKSHOP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${WORKSHOP_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "=== [1/6] Checking system packages (ffmpeg, OSMesa, OpenGL) ==="
if [[ "$(id -u)" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y --no-install-recommends \
    git curl ca-certificates build-essential ffmpeg \
    libosmesa6 libgl1 libgl1-mesa-dri libglfw3 libxcursor1 libxi6 libxinerama1
fi

echo "=== [2/6] Verifying ROCm-enabled PyTorch ==="
"${PYTHON_BIN}" - <<'PY'
import torch
assert torch.version.hip, "ROCm-enabled PyTorch (torch.version.hip) is required. Use an official rocm/pytorch image or install ROCm PyTorch wheels first."
print(f"Detected PyTorch {torch.__version__} (ROCm/HIP {torch.version.hip}), visible GPUs: {torch.cuda.device_count()}")
PY

echo "=== [3/6] Checking ROCm Warp (warp-lang) ==="
if ! "${PYTHON_BIN}" -c "import warp" >/dev/null 2>&1; then
  echo "ROCm Warp not found; building from https://github.com/ROCm/warp.git ..."
  HIP_ARCH="${HIP_ARCH:-$(${PYTHON_BIN} -c 'import torch; p = torch.cuda.get_device_properties(0) if torch.cuda.device_count() > 0 else None; print((getattr(p, "gcnArchName", "gfx1100").split(":")[0]) if p else "gfx1100")')}"
  echo "Target HIP architecture: ${HIP_ARCH}"
  WARP_SRC="${WORKSHOP_DIR}/.build-rocm-warp"
  rm -rf "${WARP_SRC}"
  git clone --depth 1 https://github.com/ROCm/warp.git "${WARP_SRC}"
  pushd "${WARP_SRC}" >/dev/null
  "${PYTHON_BIN}" build_lib.py --rocm-path="${ROCM_PATH:-/opt/rocm}" --hip-arch="${HIP_ARCH}"
  "${PYTHON_BIN}" -m pip install --no-deps -e .
  popd >/dev/null
else
  "${PYTHON_BIN}" -c "import warp; print('Found existing Warp:', warp.__version__)"
fi

echo "=== [4/6] Installing simulation, evaluation & JupyterLab packages (preserving ROCm PyTorch) ==="
CONSTRAINTS_FILE="$(mktemp)"
trap 'rm -f "${CONSTRAINTS_FILE}"' EXIT
"${PYTHON_BIN}" - <<'PY' > "${CONSTRAINTS_FILE}"
import torch
print(f"torch=={torch.__version__}")
try:
    import torchvision
    print(f"torchvision=={torchvision.__version__}")
except Exception:
    pass
PY

"${PYTHON_BIN}" -m pip install --no-cache-dir -c "${CONSTRAINTS_FILE}" \
  "mjlab==1.3.0" \
  "mujoco==3.10.0" \
  "mujoco-warp==3.8.1" \
  "onnx>=1.16.0" \
  "onnxruntime>=1.19.0" \
  "scipy>=1.13.0" \
  "matplotlib>=3.9.0" \
  "pillow>=10.0.0" \
  "colorama" \
  "jupyterlab>=4.2.0" \
  "ipywidgets>=8.1.0" \
  "ipykernel>=6.29.0" \
  "nbformat>=5.10.0" \
  "nbclient>=0.10.0"

echo "=== [5/6] Installing bundled XgoDuck task & BAM actuator packages + ROCm MJWarp patch ==="
"${PYTHON_BIN}" -m pip install --no-cache-dir --no-deps \
  -e "${WORKSHOP_DIR}/vendor/xgoduck_rl/vendor/bam" \
  -e "${WORKSHOP_DIR}/vendor/xgoduck_rl"
"${PYTHON_BIN}" "${WORKSHOP_DIR}/scripts/patch_mjwarp_rocm.py"
"${PYTHON_BIN}" -m ipykernel install --user --name python3 --display-name "Python 3 (ROCm)"

echo "=== [6/6] Running ROCm + MJWarp + OSMesa preflight check ==="
if [[ -f /opt/rocm/lib/libamdhip64.so ]]; then
  export LD_PRELOAD="/opt/rocm/lib/libamdhip64.so${LD_PRELOAD:+:$LD_PRELOAD}"
  export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export MUJOCO_GL=osmesa
export XGO_HIP_GRAPHS=0
"${PYTHON_BIN}" - <<'PY'
import torch, warp, mujoco, mjlab, mjlab_microduck, onnxruntime
print("Preflight OK:", {
    "torch": torch.__version__,
    "hip": torch.version.hip,
    "warp": warp.__version__,
    "mujoco": mujoco.__version__,
    "onnxruntime": onnxruntime.__version__,
})
PY

echo ""
echo "Setup complete! Start the workshop JupyterLab with:"
echo "  bash scripts/start_jupyter_lab.sh"
