#!/usr/bin/env bash
# Submit the CPU prepare job, then the A100 pilot job, which starts only if prepare succeeds.
# Extra sbatch options go to the GPU job, e.g.:  bash HPC/submit_pilot.sh --export=ALL,LIMIT=5
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p HPC/logs

prep=$(sbatch --parsable HPC/prepare_pilot.sbatch)
gpu=$(sbatch --parsable --dependency=afterok:"$prep" --kill-on-invalid-dep=yes "$@" HPC/pilot.sbatch)
echo "Submitted prepare job $prep and GPU pilot job $gpu (starts after $prep succeeds)."
echo "Watch: squeue -u \$USER    Logs: HPC/logs/cv-prepare-$prep.out, HPC/logs/cv-pilot-$gpu.out"
