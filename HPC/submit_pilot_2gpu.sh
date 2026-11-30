#!/usr/bin/env bash
# Submit the CPU prepare job (data + both models), then the 2-GPU pilot job, which starts only
# if prepare succeeds. Extra sbatch options go to the GPU job, e.g.:
#   bash HPC/submit_pilot_2gpu.sh --export=ALL,LIMIT=5
# Other pair of models:  CONFIGS="configs/a.yaml configs/b.yaml" bash HPC/submit_pilot_2gpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p HPC/logs
# Inherited by both jobs (sbatch exports the environment).
export CONFIGS=${CONFIGS:-"configs/pilot.yaml configs/pilot_qwen3vl8b.yaml"}

prep=$(sbatch --parsable HPC/prepare_pilot.sbatch)
gpu=$(sbatch --parsable --dependency=afterok:"$prep" --kill-on-invalid-dep=yes "$@" HPC/pilot_2gpu.sbatch)
echo "[$CONFIGS] Submitted prepare job $prep and 2-GPU pilot job $gpu (starts after $prep succeeds)."
echo "Watch: squeue -u \$USER    Logs: HPC/logs/cv-prepare-$prep.out, HPC/logs/cv-pilot2-$gpu*.out"
