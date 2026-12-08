#!/bin/bash
# 1x A100 15-min job: 16bit on CV-Bench + MMVP.
#SBATCH --job-name=cv-vis-16
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=HPC/logs/%x-%j.out
#SBATCH --requeue

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source HPC/config.sh
CONFIG=${CONFIG:-configs/exp/cv_vision_qwen3vl8b.yaml}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

run_in_env "python -u scripts/exp/run_cv_vision.py --config $CONFIG --precision 16bit"
echo "Done at $(date)"
