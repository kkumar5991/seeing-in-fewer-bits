#!/bin/bash
# CPU job: sample the pilot questions and pre-download the model weights.
# Runs on the CPU partition so the A100 never sits idle on downloads (idle GPU time still costs
# hours, and GPU nodes with low utilization for 20 min are shut down).
#   sbatch HPC/prepare_pilot.sbatch          (from the repo root)
#SBATCH --job-name=cv-prepare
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
CONFIG=${CONFIG:-configs/pilot.yaml}
DATA_DIR=$(run_in_env "python -c \"import yaml; print(yaml.safe_load(open('$CONFIG'))['paths']['data_dir'])\"" | tail -1)

echo "Job $SLURM_JOB_ID on $(hostname) at $(date) | config $CONFIG | data $DATA_DIR"

if [[ -f "$DATA_DIR/manifest.jsonl" ]]; then
  echo "$DATA_DIR/manifest.jsonl exists; not resampling (delete it to rebuild)."
else
  run_in_env "python -u scripts/build_pilot_set.py --config $CONFIG"
fi

run_in_env "python -c \"import yaml; from huggingface_hub import snapshot_download; \
m = yaml.safe_load(open('$CONFIG'))['model']['id']; print('Downloaded', m, 'to', snapshot_download(m))\""

echo "Done at $(date)"
