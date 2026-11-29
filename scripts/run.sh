#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/.runtime/site-packages:$ROOT"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TMPDIR="$ROOT/.build/tmp"
mkdir -p "$TMPDIR"
exec "${TEXALLOC_PYTHON:-python}" "$@"
