#!/bin/bash
#SBATCH --job-name=res-factorial
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=HPC/logs/%x-%A_%a.out
#SBATCH --requeue
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source HPC/exp/ood_env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
# Cooperative sentinel reaches Python through Singularity without relying on PID forwarding.
export EXP_STOP_FILE="$REPO_DIR/HPC/logs/stop-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}-${SLURM_RESTART_COUNT:-0}"
forward_stop() { touch "$EXP_STOP_FILE"; }
trap forward_stop USR1 TERM
set +e
run_in_env "python scripts/exp/run_task.py --index $SLURM_ARRAY_TASK_ID ${SMOKE:+--smoke}" &
child=$!
wait "$child"
status=$?
# A trapped signal may interrupt wait before the child exits. Wait once more.
if kill -0 "$child" 2>/dev/null; then wait "$child"; status=$?; fi
set -e
if [[ "$status" == 75 && "${SLURM_RESTART_COUNT:-0}" -lt 2 ]]; then
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  exit 0
fi
exit "$status"
