#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${TEXALLOC_PYTHON:-python}"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export MAX_JOBS="${MAX_JOBS:-2}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export TMPDIR="$ROOT/.build/tmp"
export PIP_CACHE_DIR="$ROOT/.build/pip-cache"
export TORCH_EXTENSIONS_DIR="$ROOT/.build/torch-extensions"
export PYTHONPATH="$ROOT/.runtime/site-packages:$ROOT"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$ROOT/.runtime/site-packages"
"$PY" -c 'import torch; print("Building for", torch.__version__, "CUDA", torch.version.cuda)'
for SOURCE in rasterizer simple-knn fused-ssim; do
  "$PY" -m pip install --no-deps --no-build-isolation --no-cache-dir \
    --target "$ROOT/.runtime/site-packages" "$ROOT/submodules/$SOURCE"
done
"$PY" "$ROOT/scripts/check_runtime.py"
