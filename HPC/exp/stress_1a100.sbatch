#!/bin/bash
# 1x A100 job: run 16bit then nf4 on ChartQA + HallusionBench, then analyze.
#SBATCH --job-name=cv-stress-1a100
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
CONFIG=${CONFIG:-configs/exp/stress_qwen3vl8b.yaml}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

echo "Job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  > "HPC/logs/gpu-util-$SLURM_JOB_ID.csv" &
UTIL_PID=$!
trap 'kill $UTIL_PID 2>/dev/null || true' EXIT

for precision in 16bit nf4; do
  echo "=== stress precision=$precision ($(date +%T)) ==="
  run_in_env "python -u scripts/exp/run_stress.py --config $CONFIG --precision $precision $LIMIT_ARG"
done

run_in_env "python -u scripts/exp/analyze_stress.py --config $CONFIG"
echo "Done at $(date)"
