#!/bin/bash
# CPU job: build the question set and pre-download the model weights for one or more configs.
# Runs on the CPU partition so the A100s never sit idle on downloads (idle GPU time still costs
# hours, and GPU nodes with low utilization for 20 min are shut down).
# The set is built by the config's data.builder (default scripts/build_pilot_set.py), once per
# data_dir: an existing manifest.jsonl is kept.
#   sbatch HPC/prepare.sbatch                                               (configs/pilot.yaml)
#   CONFIGS="configs/main.yaml configs/main_qwen25vl7b.yaml" sbatch HPC/prepare.sbatch
# Run from the repo root. submit_2gpu.sh and submit_pilot.sh set CONFIGS for you.
#SBATCH --job-name=cv-prepare
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
# n2c48m24 nodes have ~24 GB: --mem=32G is rejected ("Memory specification can not be satisfied").
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=HPC/logs/%x-%j.out
#SBATCH --requeue

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source HPC/config.sh
CONFIGS=${CONFIGS:-${CONFIG:-configs/pilot.yaml}}
cfg_get() { run_in_env "python -m fewerbits.config $*" | tail -1; }

echo "Job $SLURM_JOB_ID on $(hostname) at $(date) | configs: $CONFIGS"

for config in $CONFIGS; do
  data_dir=$(cfg_get "$config" paths.data_dir)
  model_id=$(cfg_get "$config" model.id)
  builder=$(cfg_get "$config" data.builder scripts/build_pilot_set.py)
  echo "=== $config | model $model_id | data $data_dir ==="
  if [[ -f "$data_dir/manifest.jsonl" ]]; then
    echo "$data_dir/manifest.jsonl exists; not rebuilding (delete $data_dir to rebuild)."
  else
    # A half-built set (job killed mid-way) has images but no manifest: start it over.
    rm -rf "${data_dir:?}/images"
    run_in_env "python -u $builder --config $config"
  fi
  run_in_env "python -c \"from huggingface_hub import snapshot_download; \
print('Downloaded $model_id to', snapshot_download('$model_id'))\""
done

echo "Done at $(date)"
