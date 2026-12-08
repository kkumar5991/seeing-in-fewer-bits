#!/bin/bash
# 2x A100 job: run 16bit (GPU 0) and nf4 (GPU 1) in parallel on ChartQA + HallusionBench, then analyze.
#SBATCH --job-name=cv-stress-a100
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
CONFIG=${CONFIG:-configs/exp/stress_qwen3vl8b.yaml}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1}"

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  > "HPC/logs/gpu-util-$SLURM_JOB_ID.csv" &
UTIL_PID=$!
trap 'kill $UTIL_PID 2>/dev/null || true' EXIT

PRECS=(16bit nf4)
PIDS=()
for i in 0 1; do
  (
    export CUDA_VISIBLE_DEVICES=${GPUS[$i]}
    echo "=== GPU ${GPUS[$i]}: ${PRECS[$i]} ($(date +%T)) ==="
    run_in_env "python -u scripts/exp/run_stress.py --config $CONFIG --precision ${PRECS[$i]} $LIMIT_ARG"
  ) > "HPC/logs/$SLURM_JOB_NAME-$SLURM_JOB_ID-gpu${GPUS[$i]}.out" 2>&1 &
  PIDS+=($!)
done

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
if [[ "$FAIL" -ne 0 ]]; then
  echo "One or more stress runs failed; check per-GPU logs." >&2
  exit 1
fi

run_in_env "python -u scripts/exp/analyze_stress.py --config $CONFIG"
echo "Done at $(date)"
