#!/bin/bash
#SBATCH --job-name=res-analysis
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=03:00:00
#SBATCH --output=HPC/logs/%x-%j.out
#SBATCH --requeue
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source HPC/exp/ood_env.sh
run_in_env 'python scripts/exp/analyze_resolution.py'
run_in_env 'python scripts/exp/net_gain_router.py --model qwen25vl7b'
run_in_env 'python scripts/exp/net_gain_router.py --model qwen3vl8b'
echo ANALYSIS_COMPLETE
