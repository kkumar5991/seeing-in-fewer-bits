#!/bin/bash
# E2: nf4 with vision tower in 16-bit for both models in parallel on 2x A100, then E2 analysis.
#SBATCH --job-name=cv-e2-v16
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=HPC/logs/%x-%j.out
#SBATCH --requeue

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source HPC/config.sh
LIMIT_ARG=${LIMIT:+--limit $LIMIT}
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1}"

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

echo "Job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  > "HPC/logs/gpu-util-$SLURM_JOB_ID.csv" &
UTIL_PID=$!
trap 'kill $UTIL_PID 2>/dev/null || true' EXIT

CFGS=(configs/exp/vision16_qwen3vl8b.yaml configs/exp/vision16_qwen25vl7b.yaml)
PIDS=()
for i in 0 1; do
  (
    export CUDA_VISIBLE_DEVICES=${GPUS[$i]}
    echo "=== GPU ${GPUS[$i]}: ${CFGS[$i]} nf4 ($(date +%T)) ==="
    run_in_env "python -u scripts/run_inference.py --config ${CFGS[$i]} --precision nf4 $LIMIT_ARG"
  ) > "HPC/logs/$SLURM_JOB_NAME-$SLURM_JOB_ID-gpu${GPUS[$i]}.out" 2>&1 &
  PIDS+=($!)
done

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
if [[ "$FAIL" -ne 0 ]]; then
  echo "One or more E2 GPU runs failed; check per-GPU logs." >&2
  exit 1
fi

run_in_env "python -u scripts/exp/analyze_e2.py"
echo "Done at $(date)"
