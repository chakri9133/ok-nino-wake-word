#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${HOME}/namaste-train-venv/bin/python"
export TF_FORCE_GPU_ALLOW_GROWTH=true
ARGS=(
  --output-name namaste_v2_fp16
  --wake-word namaste
  --positives-dir namaste/generated_samples
  --real-dir namaste/real_samples
  --confusable-dir namaste/hard_negatives
  --probability-cutoff 0.5
  --sliding-window-size 8
  --tensor-arena-size 500000
  --quant fp16
)
"$PY" scripts/train_local.py --step train --resume "${ARGS[@]}"
"$PY" scripts/train_local.py --step export "${ARGS[@]}"
