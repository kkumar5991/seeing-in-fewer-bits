#!/bin/bash
# GPU job on a 2x A100 node: every (config, precision) run of a set, spread over both GPUs.
# Use HPC/submit_2gpu.sh, which prepares data + models first and sets CONFIGS / time / name:
#   bash HPC/submit_2gpu.sh pilot     configs/pilot.yaml + configs/pilot_qwen3vl8b.yaml
#   bash HPC/submit_2gpu.sh main      configs/main.yaml  + configs/main_qwen25vl7b.yaml
#
# The runs form a queue, and each GPU takes the next one when it finishes the last, so both GPUs
# stay busy until the queue is empty (nodes whose GPUs sit at low utilization for 20 min are shut
# down). PRECISIONS sets the queue order: longest first (int8) balances the two GPUs best.
# Each run is its own process, so peak-memory numbers are clean. run_inference.py resumes per
# question and skips finished runs without loading the model, so a requeued job picks up where
# it stopped. Afterwards, every config is summarized.
# Don't run this and pilot.sbatch on the same config at the same time: both would append to the
# same outputs.
#
# Direct use, once data and models are cached (CONFIGS defaults to the pilot pair):
#   sbatch HPC/run_2gpu.sbatch
#   sbatch --export=ALL,LIMIT=5 HPC/run_2gpu.sbatch                          # 5 questions per run
#   CONFIGS="configs/a.yaml configs/b.yaml" sbatch --time=04:00:00 HPC/run_2gpu.sbatch
#
# Logs: HPC/logs/<job-name>-<jobid>.out (overview: which GPU runs what, OK/FAILED),
#       HPC/logs/<job-name>-<jobid>-gpu<N>.out (full output per GPU),
#       HPC/logs/gpu-util-<jobid>.csv (both GPUs, once a minute).
#SBATCH --job-name=cv-pilot2
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=HPC/logs/%x-%j.out
#SBATCH --requeue

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source HPC/config.sh
CONFIGS=${CONFIGS:-"configs/pilot.yaml configs/pilot_qwen3vl8b.yaml"}
PRECISIONS=${PRECISIONS:-"int8 nf4 16bit"}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}
NAME=${SLURM_JOB_NAME:-cv-run2}
read -ra CFGS <<< "$CONFIGS"
# Slurm lists the GPUs it gave this job in CUDA_VISIBLE_DEVICES; each worker gets one of them.
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1}"

# Weights and data were fetched by the CPU job; fail fast instead of downloading on GPU time.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

echo "Job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
echo "Configs: $CONFIGS | precisions: $PRECISIONS${LIMIT:+ | limit $LIMIT}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  > "HPC/logs/gpu-util-$SLURM_JOB_ID.csv" &
UTIL_PID=$!
disown "$UTIL_PID"   # no "Terminated" message when the EXIT trap stops it
WORK=$(mktemp -d "${TMPDIR:-/tmp}/cv-queue.XXXXXX")
trap 'kill $UTIL_PID 2>/dev/null || true; rm -rf "$WORK"' EXIT

# The queue: one line per run, precision-major so the long runs start first.
for precision in $PRECISIONS; do
  for config in "${CFGS[@]}"; do echo "$config $precision"; done
done > "$WORK/queue"
: > "$WORK/failed"

# Pop the first line of the queue. mkdir is atomic, so it works as a lock between the workers.
next_run() {
  until mkdir "$WORK/lock" 2>/dev/null; do sleep 0.2; done
  local line
  line=$(head -n 1 "$WORK/queue")
  tail -n +2 "$WORK/queue" > "$WORK/queue.tmp" && mv "$WORK/queue.tmp" "$WORK/queue"
  rmdir "$WORK/lock"
  [[ -n $line ]] && echo "$line"
}

# One worker per GPU: take runs until the queue is empty. Status lines go to the overview (fd 3).
worker() {
  local gpu=$1 run config precision t0
  export CUDA_VISIBLE_DEVICES=$gpu
  while run=$(next_run); do
    read -r config precision <<< "$run"
    t0=$(date +%s)
    echo "$(date +%T)  GPU $gpu  start  $config $precision" >&3
    echo "=== $config | $precision ($(date +%T)) ==="
    if run_in_env "python -u scripts/run_inference.py --config $config --precision $precision $LIMIT_ARG"; then
      echo "$(date +%T)  GPU $gpu  done   $config $precision ($(( ($(date +%s) - t0) / 60 )) min)" >&3
    else
      echo "$(date +%T)  GPU $gpu  FAILED $config $precision (see $NAME-$SLURM_JOB_ID-gpu$gpu.out)" >&3
      echo "$config $precision" >> "$WORK/failed"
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

for config in "${CFGS[@]}"; do
  out_dir=$(run_in_env "python -m fewerbits.config $config paths.outputs_dir" | tail -1)
  if run_in_env "python scripts/summarize.py --config $config" > /dev/null 2>"$WORK/summary.err"; then
    echo "Summary: $out_dir/summary.md"
  else
    echo "Summary FAILED for $config:"; tail -5 "$WORK/summary.err" | sed 's/^/    /'
  fi
done

echo "Done at $(date). GPU utilization log: HPC/logs/gpu-util-$SLURM_JOB_ID.csv"
if [[ -s "$WORK/failed" ]]; then
  echo "Failed runs:"; sed 's/^/    /' "$WORK/failed"
  exit 1
fi
