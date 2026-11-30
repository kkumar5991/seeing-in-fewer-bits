#!/usr/bin/env bash
# Submit the CPU prepare job, then the 1-GPU pilot job, which starts only if prepare succeeds.
# Extra sbatch options go to the GPU job, e.g.:  bash HPC/submit_pilot.sh --export=ALL,LIMIT=5
# Other model:  CONFIG=configs/pilot_qwen3vl8b.yaml bash HPC/submit_pilot.sh
# For both models on a 2-GPU node, use submit_pilot_2gpu.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p HPC/logs
export CONFIG=${CONFIG:-configs/pilot.yaml}   # inherited by both jobs (sbatch exports the environment)
unset CONFIGS

prep=$(sbatch --parsable HPC/prepare_pilot.sbatch)
gpu=$(sbatch --parsable --dependency=afterok:"$prep" --kill-on-invalid-dep=yes "$@" HPC/pilot.sbatch)
echo "[$CONFIG] Submitted prepare job $prep and GPU pilot job $gpu (starts after $prep succeeds)."
echo "Watch: squeue -u \$USER    Logs: HPC/logs/cv-prepare-$prep.out, HPC/logs/cv-pilot-$gpu.out"
