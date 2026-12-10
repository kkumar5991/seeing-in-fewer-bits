#!/bin/bash
#SBATCH --job-name=res-prepare
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=HPC/logs/%x-%j.out
#SBATCH --requeue
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source HPC/exp/ood_env.sh
[[ -f data/pilot/manifest.jsonl ]] || run_in_env 'python scripts/build_pilot_set.py'
[[ -f data/main/manifest.jsonl ]] || run_in_env 'python scripts/build_main_set.py'
run_in_env 'python scripts/exp/verify_main.py'
run_in_env "python -c \"from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct'); snapshot_download('Qwen/Qwen3-VL-8B-Instruct')\""
echo PREPARATION_COMPLETE
