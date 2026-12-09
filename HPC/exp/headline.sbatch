#!/bin/bash
# Headline runs (HPC/exp/headline_runs.txt) as ONE job: the runs form a queue, and every GPU the
# job gets takes the next run when it finishes the last. Then the layer check and the analyses.
# Submit with HPC/exp/submit_headline.sh, which builds data/cv_vision first if it is missing.
#   2 x A100 (default):  ~30 min wall     1 x A100:  ~60 min     L4s also work (slower; see submit_headline.sh)
# Logs: HPC/logs/<job-name>-<jobid>.out (overview), ...-gpu<N>.out (per GPU), gpu-util-<jobid>.csv.
#SBATCH --job-name=cv-headline
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=HPC/logs/%x-%j.out
#SBATCH --requeue

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source HPC/config.sh
RUNS=${RUNS:-HPC/exp/headline_runs.txt}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}
NAME=${SLURM_JOB_NAME:-cv-headline}
# Slurm lists the GPUs it gave this job; one worker per GPU (1 GPU = the runs one after another).
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

echo "Job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
echo "Runs: $RUNS | GPUs: ${GPUS[*]}${LIMIT:+ | limit $LIMIT}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  > "HPC/logs/gpu-util-$SLURM_JOB_ID.csv" &
UTIL_PID=$!
disown "$UTIL_PID"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/cv-headline.XXXXXX")
trap 'kill $UTIL_PID 2>/dev/null || true; rm -rf "$WORK"' EXIT

grep -Ev '^[[:space:]]*(#|$)' "$RUNS" > "$WORK/queue"
: > "$WORK/failed"

# Pop the first line of the queue; mkdir is atomic, so it works as a lock between the workers.
next_run() {
  until mkdir "$WORK/lock" 2>/dev/null; do sleep 0.2; done
  local line
  line=$(head -n 1 "$WORK/queue")
  tail -n +2 "$WORK/queue" > "$WORK/queue.tmp" && mv "$WORK/queue.tmp" "$WORK/queue"
  rmdir "$WORK/lock"
  [[ -n $line ]] && echo "$line"
}

worker() {
  local gpu=$1 run script config precision t0
  export CUDA_VISIBLE_DEVICES=$gpu
  while run=$(next_run); do
    read -r script config precision extra <<< "$run"   # extra: optional script arguments
    t0=$(date +%s)
    echo "$(date +%T)  GPU $gpu  start  $config $precision $extra" >&3
    echo "=== $script $config $precision ($(date +%T)) ==="
    if run_in_env "python -u $script --config $config --precision $precision $extra $LIMIT_ARG"; then
      echo "$(date +%T)  GPU $gpu  done   $config $precision $extra ($(( ($(date +%s) - t0) / 60 )) min)" >&3
    else
      echo "$(date +%T)  GPU $gpu  FAILED $config $precision $extra (see $NAME-$SLURM_JOB_ID-gpu$gpu.out)" >&3
      echo "$config $precision $extra" >> "$WORK/failed"
    fi
  done
}

exec 3>&1
PIDS=()
for gpu in "${GPUS[@]}"; do
  worker "$gpu" > "HPC/logs/$NAME-$SLURM_JOB_ID-gpu$gpu.out" 2>&1 &
  PIDS+=($!)
done
wait "${PIDS[@]}" || true

if [[ -n $LIMIT_ARG ]]; then
  echo "Quick check (LIMIT=$LIMIT): skipping the analyses."
else
  bash "${POST:-HPC/exp/headline_post.sh}" || echo "Some post-run steps failed (see above)."
fi

echo "Done at $(date)."
if [[ -s "$WORK/failed" ]]; then
  echo "Failed runs (resubmit the same command; finished runs are skipped):"; sed 's/^/    /' "$WORK/failed"
  exit 1
fi
