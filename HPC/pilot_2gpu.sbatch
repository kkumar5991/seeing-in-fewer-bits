#!/bin/bash
# GPU job on a 2x A100 node: two pilots in parallel, one model per GPU.
#   GPU 0: configs/pilot.yaml            Qwen2.5-VL-7B
#   GPU 1: configs/pilot_qwen3vl8b.yaml  Qwen3-VL-8B
# Each GPU runs 16bit -> int8 -> nf4 for its model (one process per precision, so peak-memory
# numbers are clean), then summarizes. Both GPUs start at once, so neither sits idle
# (nodes whose GPUs stay at low utilization for 20 min are shut down).
# Resumes per question after a requeue, like pilot.sbatch. Don't run this and pilot.sbatch on the
# same config at the same time: both would append to the same outputs.
#
# Submit from the repo root with HPC/submit_pilot_2gpu.sh (prepares data + both models first),
# or directly once both models are cached:
#   sbatch HPC/pilot_2gpu.sbatch
#   sbatch --export=ALL,LIMIT=5 HPC/pilot_2gpu.sbatch                         # quick check, 5 questions per precision
#   sbatch --export=ALL,PRECISIONS="nf4" HPC/pilot_2gpu.sbatch                # subset of precisions
#   CONFIGS="configs/a.yaml configs/b.yaml" sbatch HPC/pilot_2gpu.sbatch      # other pair of models
#
# Logs: HPC/logs/cv-pilot2-<jobid>.out (overview), one HPC/logs/cv-pilot2-<jobid>-<config>.out per GPU,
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
PRECISIONS=${PRECISIONS:-"16bit int8 nf4"}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}
read -ra CFGS <<< "$CONFIGS"
# Slurm lists the GPUs it gave this job in CUDA_VISIBLE_DEVICES; each worker gets one of them.
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
if (( ${#CFGS[@]} > ${#GPUS[@]} )); then
  echo "${#CFGS[@]} configs but only ${#GPUS[@]} GPUs (${CUDA_VISIBLE_DEVICES:-unset})" >&2
  exit 1
fi

# Weights and data were fetched by the CPU job; fail fast instead of downloading on GPU time.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

echo "Job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  > "HPC/logs/gpu-util-$SLURM_JOB_ID.csv" &
UTIL_PID=$!
trap 'kill $UTIL_PID 2>/dev/null || true' EXIT

# One model on one GPU: every precision, then the summary.
run_pilot() {
  local config=$1
  for precision in $PRECISIONS; do
    echo "=== $config | $precision ($(date +%T)) ==="
    run_in_env "python -u scripts/run_inference.py --config $config --precision $precision $LIMIT_ARG" || return 1
  done
  run_in_env "python scripts/summarize.py --config $config" > /dev/null || return 1
  echo "Summary: $(run_in_env "python -m fewerbits.config $config paths.outputs_dir" | tail -1)/summary.md"
}

PIDS=() LOGS=()
for i in "${!CFGS[@]}"; do
  config=${CFGS[$i]} gpu=${GPUS[$i]}
  log="HPC/logs/cv-pilot2-$SLURM_JOB_ID-$(basename "$config" .yaml).out"
  ( export CUDA_VISIBLE_DEVICES=$gpu; run_pilot "$config" ) > "$log" 2>&1 &
  PIDS+=($!) LOGS+=("$log")
  echo "GPU $gpu: $config -> $log"
done

status=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "OK      ${CFGS[$i]} ($(date +%T)): $(tail -1 "${LOGS[$i]}")"
  else
    echo "FAILED  ${CFGS[$i]} ($(date +%T)). Last lines of ${LOGS[$i]}:"
    tail -20 "${LOGS[$i]}" | sed 's/^/    /'
    status=1
  fi
done
echo "Done at $(date). GPU utilization log: HPC/logs/gpu-util-$SLURM_JOB_ID.csv"
exit $status
