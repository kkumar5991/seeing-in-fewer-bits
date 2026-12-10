#!/usr/bin/env bash
# Run from an NYU Cloud Bursting OOD terminal. Downloads use a CPU job.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# )); then
  echo 'Usage: [LIMIT=5] bash HPC/submit_ood_pilot.sh' >&2
  exit 2
fi
export ACCOUNT=csci_ga_3033_91-2026fa
export CONFIG=configs/exp/ood_pilot.yaml
export LIMIT=${LIMIT:-5}
export PRECISIONS='16bit int8 nf4'
unset CONFIGS
[[ "$LIMIT" =~ ^[1-9][0-9]*$ ]] || { echo 'LIMIT must be a positive integer' >&2; exit 2; }
(( LIMIT <= 100 )) || { echo 'Pilot LIMIT must be at most 100' >&2; exit 2; }
mkdir -p HPC/logs
prep=$(sbatch --parsable --account="$ACCOUNT" --partition=n2c48m24 HPC/prepare.sbatch)
if ! gpu=$(sbatch --parsable --account="$ACCOUNT" --partition=c12m85-a100-1 \
  --gres=gpu:1 --time=00:30:00 --dependency="afterok:$prep" \
  --kill-on-invalid-dep=yes HPC/pilot.sbatch); then
  echo "GPU submission failed; CPU preparation job $prep may still be running." >&2
  exit 1
fi
printf 'Prepare: %s\nA100 pilot: %s\nAccount: %s\n' "$prep" "$gpu" "$ACCOUNT"
