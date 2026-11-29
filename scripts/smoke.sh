#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash scripts/smoke.sh SCENE OUTPUT [TEXTURE_CACHE]" >&2
  exit 2
fi
SCENE="$(realpath "$1")"
OUTPUT="$(realpath -m "$2")"
if [[ -e "$OUTPUT" || -e "${OUTPUT}_reload" ]]; then
  echo "Refusing an existing smoke or reload directory" >&2
  exit 2
fi
EXTRA=()
if [[ $# -eq 3 ]]; then EXTRA+=(--texture-cache "$(realpath "$3")"); fi
bash "$ROOT/scripts/run.sh" "$ROOT/train.py" -s "$SCENE" -m "$OUTPUT" \
  --scene-name counter --seed 2 --stop-at 1600 --limit-test-views 2 \
  --gpu-memory-fraction "${TEXALLOC_SMOKE_MEMORY_FRACTION:-0.5}" "${EXTRA[@]}"
bash "$ROOT/scripts/run.sh" "$ROOT/metrics.py" --renders "$OUTPUT/test/ours_1600"
bash "$ROOT/scripts/run.sh" "$ROOT/render.py" -s "$SCENE" -m "$OUTPUT" -o "${OUTPUT}_reload" --limit-views 2
bash "$ROOT/scripts/run.sh" "$ROOT/tests/audit_smoke.py" --output "$OUTPUT" --reload "${OUTPUT}_reload" --record "$OUTPUT/smoke-audit.json"
bash "$ROOT/scripts/run.sh" "$ROOT/scripts/plot_population.py" -m "$OUTPUT"
