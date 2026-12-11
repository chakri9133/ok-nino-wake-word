#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${HOME}/namaste-train-venv/bin/python"
if [[ ! -x "$PY" ]]; then
  python3 -m venv "${HOME}/namaste-train-venv"
fi
export TF_FORCE_GPU_ALLOW_GROWTH=true
# Features from the v3 run are reused. Do not delete them.
ARGS=(
  --output-name namaste_v4_large_fp16
  --model-size large
  --wake-word namaste
  --positives-dir namaste/generated_samples
  --real-dir namaste/real_samples
  --confusable-dir namaste/hard_negatives
  --probability-cutoff 0.95
  --sliding-window-size 8
  --tensor-arena-size 2000000
  --quant fp16
)
"$PY" scripts/train_local.py --step train --resume "${ARGS[@]}"
"$PY" scripts/train_local.py --step export "${ARGS[@]}"
