#!/bin/bash
# CPU job: download and build data/stress (ChartQA + HallusionBench).
#SBATCH --job-name=cv-stress-prep
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=HPC/logs/%x-%j.out
#SBATCH --requeue

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source HPC/config.sh
CONFIG=${CONFIG:-configs/exp/stress_qwen3vl8b.yaml}

run_in_env "python -u scripts/exp/build_stress_set.py --config $CONFIG"
echo "Done at $(date)"
