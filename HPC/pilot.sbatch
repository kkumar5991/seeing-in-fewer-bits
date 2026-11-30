#!/bin/bash
# GPU job: run the pilot for one model at 16bit, int8, and nf4 on one A100, then summarize.
# Default model: configs/pilot.yaml (Qwen2.5-VL-7B). For two models at once, see pilot_2gpu.sbatch.
# Each precision runs in its own process so peak-memory numbers are clean.
# run_inference.py resumes per question and flushes on SIGTERM, so a requeued job picks up where it stopped.
# Don't run this and pilot_2gpu.sbatch on the same config at the same time: both would append
# to the same outputs. Re-running after the other finished is fine (finished questions are skipped).
#
# Submit from the repo root after prepare_pilot.sbatch has finished (or use submit_pilot.sh):
#   sbatch HPC/pilot.sbatch
#   sbatch --export=ALL,LIMIT=5 HPC/pilot.sbatch                                # quick check, 5 questions per precision
#   sbatch --export=ALL,PRECISIONS="nf4" HPC/pilot.sbatch                       # subset of precisions
#   sbatch --export=ALL,CONFIG=configs/pilot_qwen3vl8b.yaml HPC/pilot.sbatch    # the other model
#SBATCH --job-name=cv-pilot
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
CONFIG=${CONFIG:-configs/pilot.yaml}
PRECISIONS=${PRECISIONS:-"16bit int8 nf4"}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}

# Weights and data were fetched by the CPU job; fail fast instead of downloading on GPU time.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

echo "Job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date) | config $CONFIG | commit $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Log GPU utilization every 60 s, to check against the 20-minute low-utilization shutdown.
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  > "HPC/logs/gpu-util-$SLURM_JOB_ID.csv" &
UTIL_PID=$!
trap 'kill $UTIL_PID 2>/dev/null || true' EXIT

for precision in $PRECISIONS; do
  echo "=== $precision ($(date +%T)) ==="
  run_in_env "python -u scripts/run_inference.py --config $CONFIG --precision $precision $LIMIT_ARG"
done

run_in_env "python scripts/summarize.py --config $CONFIG" > /dev/null
OUT_DIR=$(run_in_env "python -m fewerbits.config $CONFIG paths.outputs_dir" | tail -1)
echo "Done at $(date). Summary: $OUT_DIR/summary.md | GPU utilization log: HPC/logs/gpu-util-$SLURM_JOB_ID.csv"
