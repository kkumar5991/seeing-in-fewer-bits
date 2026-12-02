#!/bin/bash
# E1 setup (c) on 2x L4 (g2-standard-24): dual-resident nf4 (GPU 0) + 16bit (GPU 1) on test fold.
#SBATCH --job-name=cv-e1-l4-2g
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=g2-standard-24
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --output=HPC/logs/%x-%j.out
#SBATCH --requeue

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source HPC/config.sh
CONFIG=${CONFIG:-configs/exp/e1_l4.yaml}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

echo "Job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  > "HPC/logs/gpu-util-$SLURM_JOB_ID.csv" &
UTIL_PID=$!
trap 'kill $UTIL_PID 2>/dev/null || true' EXIT

echo "=== E1 setup=c (2x L4 dual-resident) ($(date +%T)) ==="
run_in_env "python -u scripts/exp/run_e1.py --config $CONFIG --setup c $LIMIT_ARG"
run_in_env "python -u scripts/exp/analyze_e1.py --config $CONFIG"
echo "Done at $(date)"
