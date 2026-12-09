#!/bin/bash
# One headline run on one GPU: RUN="<script> <config> <precision> [extra args]" (a line of a run list).
# Submitted per line by `bash HPC/exp/submit_headline.sh --split`, so each run starts as soon as any
# single GPU is free instead of waiting for a whole node.
#SBATCH --job-name=cv-hl-one
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=HPC/logs/%x-%j.out
#SBATCH --requeue

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source HPC/config.sh
: "${RUN:?set RUN=\"<script> <config> <precision>\"}"
read -r script config precision extra <<< "$RUN"
LIMIT_ARG=${LIMIT:+--limit $LIMIT}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

echo "Job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date) | $RUN${LIMIT:+ | limit $LIMIT}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
run_in_env "python -u $script --config $config --precision $precision $extra $LIMIT_ARG"
echo "Done at $(date)"
