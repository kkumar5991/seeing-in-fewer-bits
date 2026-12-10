#!/bin/bash
# Submit CPU preparation, 8 model/placement restart checks, then 24 cells (max 2 A100s).
set -euo pipefail
cd "$(dirname "$0")/../.."
source HPC/exp/ood_env.sh
mkdir -p HPC/logs
prep=$(sbatch --parsable HPC/exp/resolution_prepare.sbatch)
smoke=$(sbatch --parsable --array=0-3,12-15%2 --time=00:20:00 --export=ALL,SMOKE=1 --dependency="afterok:$prep" --kill-on-invalid-dep=yes HPC/exp/resolution_array.sbatch)
unset SMOKE
full=$(sbatch --parsable --array=0-23%2 --dependency="afterok:$smoke" --kill-on-invalid-dep=yes HPC/exp/resolution_array.sbatch)
printf 'CPU preparation %s\nRestart validation %s\nFull factorial %s\n' "$prep" "$smoke" "$full"
post=$(sbatch --parsable --dependency="afterok:$full" --kill-on-invalid-dep=yes HPC/exp/resolution_post.sbatch)
printf 'CPU analysis %s\n' "$post"
