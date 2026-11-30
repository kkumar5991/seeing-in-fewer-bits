#!/bin/bash
# CPU job: sample the pilot questions and pre-download the model weights for one or more configs.
# Runs on the CPU partition so the A100 never sits idle on downloads (idle GPU time still costs
# hours, and GPU nodes with low utilization for 20 min are shut down).
#   sbatch HPC/prepare_pilot.sbatch                                          (configs/pilot.yaml)
#   CONFIGS="configs/pilot.yaml configs/pilot_qwen3vl8b.yaml" sbatch HPC/prepare_pilot.sbatch
# Run from the repo root. The submit_pilot*.sh scripts set CONFIGS for you.
#SBATCH --job-name=cv-prepare
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=HPC/logs/%x-%j.out
#SBATCH --requeue

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source HPC/config.sh
CONFIGS=${CONFIGS:-${CONFIG:-configs/pilot.yaml}}
cfg_get() { run_in_env "python -m fewerbits.config $1 $2" | tail -1; }

echo "Job $SLURM_JOB_ID on $(hostname) at $(date) | configs: $CONFIGS"

for config in $CONFIGS; do
  data_dir=$(cfg_get "$config" paths.data_dir)
  model_id=$(cfg_get "$config" model.id)
  echo "=== $config | model $model_id | data $data_dir ==="
  if [[ -f "$data_dir/manifest.jsonl" ]]; then
    echo "$data_dir/manifest.jsonl exists; not resampling (delete it to rebuild)."
  else
    run_in_env "python -u scripts/build_pilot_set.py --config $config"
  fi
  run_in_env "python -c \"from huggingface_hub import snapshot_download; \
print('Downloaded $model_id to', snapshot_download('$model_id'))\""
done

echo "Done at $(date)"
