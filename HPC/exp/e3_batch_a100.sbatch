#!/bin/bash
# E3: batched throughput on 1x A100 (c12m85-a100-1), 16bit / int8 / nf4 x batch 1 / 4 / 8 / 16.
#SBATCH --job-name=cv-e3-a100
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=HPC/logs/%x-%j.out
#SBATCH --requeue

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source HPC/config.sh
CONFIG=${CONFIG:-configs/exp/e3_batch.yaml}
OUT=${OUT:-outputs/exp_batch_a100}

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

echo "Job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  > "HPC/logs/gpu-util-$SLURM_JOB_ID.csv" &
UTIL_PID=$!
trap 'kill $UTIL_PID 2>/dev/null || true' EXIT

for precision in 16bit int8 nf4; do
  echo "=== E3 A100 precision=$precision ($(date +%T)) ==="
  run_in_env "python -u scripts/exp/bench_batch.py --config $CONFIG --precision $precision --out $OUT"
done

run_in_env "python -u scripts/exp/analyze_e3.py --inputs outputs/exp_batch_a100 outputs/exp_batch_l4"
echo "Done at $(date)"
