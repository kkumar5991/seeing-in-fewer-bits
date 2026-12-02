#!/bin/bash
# E1 setups (a) and (b) on 1x L4 (g2-standard-12): nf4 and 16bit on test fold (598 questions).
#SBATCH --job-name=cv-e1-l4
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=g2-standard-12
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=HPC/logs/%x-%j.out
#SBATCH --requeue

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source HPC/config.sh
CONFIG=${CONFIG:-configs/exp/e1_l4.yaml}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

echo "Job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  > "HPC/logs/gpu-util-$SLURM_JOB_ID.csv" &
UTIL_PID=$!
trap 'kill $UTIL_PID 2>/dev/null || true' EXIT

for setup in a b; do
  for precision in nf4 16bit; do
    echo "=== E1 setup=$setup precision=$precision ($(date +%T)) ==="
    run_in_env "python -u scripts/exp/run_e1.py --config $CONFIG --setup $setup --precision $precision $LIMIT_ARG"
  done
done

run_in_env "python -u scripts/exp/analyze_e1.py --config $CONFIG"
echo "Done at $(date)"
