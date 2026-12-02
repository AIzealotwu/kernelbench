#!/usr/bin/env bash
set -uo pipefail
mkdir -p /logs/verifier

python3 -I /tests/verify_kernel.py \
  --ref /tests/ref_model.py \
  --candidate /workspace/model_new.py \
  --output-dir /logs/verifier \
  --backend auto \
  --precision fp32 \
  --level 2 \
  --scoring-mode hybrid_speedup || {
    rc=$?
    if [ ! -f /logs/verifier/reward.txt ]; then
      echo "0.0" > /logs/verifier/reward.txt
      echo '{"reward": 0.0}' > /logs/verifier/reward.json
      printf '{"compiled": false, "static_check_passed": false, "correctness": false, "fast_0": 0, "fast_1": 0, "fast_2": 0, "reward": 0.0, "score_100": 0.0, "error": "Verifier process terminated abnormally (exit_code=%d, likely CUDA/C++ extension segfault or OOM)"}\n' "$rc" > /logs/verifier/kernelbench_metrics.json
    fi
    exit 0
  }
