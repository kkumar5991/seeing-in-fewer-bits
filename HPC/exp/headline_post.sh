#!/bin/bash
# After the headline runs: check which layers each run quantized, then run the analyses.
# Called at the end of headline.sbatch and by headline_post.sbatch (--split mode). By hand, from
# the repo root on a compute node:  bash HPC/exp/headline_post.sh
# Every step runs even if an earlier one fails; the exit code is 1 if any failed.
set -uo pipefail
cd "$(dirname "$0")/../.."
source HPC/config.sh

FAIL=0
step() {
  echo "=== $1 ($(date +%T)) ==="
  run_in_env "$2" || { echo "*** FAILED: $1"; FAIL=1; }
}

step "check quantized layers" "python scripts/exp/check_quantized_layers.py"
step "components (main set)" "python scripts/analyze_components.py"
step "CV-Bench + MMVP, Qwen3-VL-8B" \
  "python scripts/exp/analyze_cv_vision.py --config configs/exp/cv_vision_qwen3vl8b.yaml \
   --variant nf4_vision16=outputs/exp_cv_vision16_qwen3vl8b/nf4.jsonl"
step "CV-Bench + MMVP, Qwen2.5-VL-7B" \
  "python scripts/exp/analyze_cv_vision.py --config configs/exp/cv_vision_qwen25vl7b.yaml \
   --variant nf4_vision16=outputs/exp_cv_vision16_qwen25vl7b/nf4.jsonl"

echo "Results: outputs/components/components.md, outputs/exp_cv_vision_*/cv_vision.md"
exit $FAIL
