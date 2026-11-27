#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier

python3 -I /tests/verify_kernel.py \
  --ref /tests/ref_model.py \
  --candidate /workspace/model_new.py \
  --output-dir /logs/verifier \
  --backend auto \
  --precision fp32 \
  --level 2 \
  --scoring-mode hybrid_speedup
