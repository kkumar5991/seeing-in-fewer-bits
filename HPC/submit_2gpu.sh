#!/usr/bin/env bash
# Submit the CPU prepare job (question set + model weights), then the 2-GPU job, which starts
# only if prepare succeeds.
#   bash HPC/submit_2gpu.sh pilot                              # both pilot models, ~10 min
#   bash HPC/submit_2gpu.sh main                               # main set on both models, ~2 h
#   bash HPC/submit_2gpu.sh main --export=ALL,LIMIT=5          # quick check first
# Extra sbatch options go to the GPU job.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p HPC/logs

set_name=${1:?usage: bash HPC/submit_2gpu.sh pilot|main [sbatch options for the GPU job]}
shift
case $set_name in
  pilot) configs="configs/pilot.yaml configs/pilot_qwen3vl8b.yaml"; time=01:00:00 ;;
  # ~3k questions x 3 precisions x 2 models: ~2 h per GPU at the pilot's speed.
  main)  configs="configs/main.yaml configs/main_qwen25vl7b.yaml";  time=04:00:00 ;;
  *) echo "unknown set '$set_name' (pilot or main)" >&2; exit 1 ;;
esac
# Inherited by both jobs (sbatch exports the environment).
export CONFIGS=${CONFIGS:-$configs}

prep=$(sbatch --parsable HPC/prepare.sbatch)
gpu=$(sbatch --parsable --job-name="cv-$set_name" --time="$time" \
  --dependency=afterok:"$prep" --kill-on-invalid-dep=yes "$@" HPC/run_2gpu.sbatch)
echo "[$set_name: $CONFIGS] Submitted prepare job $prep and 2-GPU job $gpu (starts after $prep succeeds)."
echo "Watch: squeue -u \$USER    Logs: HPC/logs/cv-prepare-$prep.out, HPC/logs/cv-$set_name-$gpu.out"
