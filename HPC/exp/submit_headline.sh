#!/usr/bin/env bash
# Submit the headline runs (HPC/exp/headline_runs.txt), building data/cv_vision first if missing.
#
#   bash HPC/exp/submit_headline.sh                  # ONE job on 2 x A100: a queue over both GPUs (~30 min)
#   bash HPC/exp/submit_headline.sh --split          # one 1-GPU job per run, all queued at once, then a
#                                                    # CPU job for the analyses once all have ended
# Extra options go to every GPU job, e.g. another partition:
#   bash HPC/exp/submit_headline.sh -p c12m85-a100-1 --gres=gpu:1 --cpus-per-task=8 --mem=64G   # 1 x A100
#   bash HPC/exp/submit_headline.sh -p g2-standard-24 --mem=80G                                 # 2 x L4
#   bash HPC/exp/submit_headline.sh --split -p g2-standard-12 --mem=40G                          # 1-GPU L4 jobs
#   bash HPC/exp/submit_headline.sh --export=ALL,LIMIT=5                                         # quick check
# Run from anywhere inside the repo; data/main and the model weights must already exist.
# Other run lists (e.g. experiment 1): RUNS=HPC/exp/mech_runs.txt POST=HPC/exp/mech_post.sh bash $0 --split
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p HPC/logs

SPLIT=0
if [[ ${1:-} == --split ]]; then SPLIT=1; shift; fi
RUNS=${RUNS:-HPC/exp/headline_runs.txt}   # another run list: RUNS=... POST=... bash $0

[[ -f data/main/manifest.jsonl ]] || { echo "data/main/manifest.jsonl is missing: build the main set first" >&2; exit 1; }

DEP=()
if [[ ! -f data/cv_vision/manifest.jsonl ]]; then
  prep=$(sbatch --parsable HPC/exp/cv_vision_prepare.sbatch)
  DEP=(--dependency=afterok:"$prep" --kill-on-invalid-dep=yes)
  echo "data/cv_vision missing: submitted CPU prepare job $prep (GPU jobs wait for it)."
fi

if (( ! SPLIT )); then
  job=$(sbatch --parsable ${DEP[@]+"${DEP[@]}"} "$@" HPC/exp/headline.sbatch)
  echo "Submitted headline job $job: $(grep -cEv '^[[:space:]]*(#|$)' "$RUNS") runs, then the analyses."
  echo "Watch: squeue -u \$USER    Overview: HPC/logs/cv-headline-$job.out"
  exit 0
fi

JOBS=()
while read -r script config precision extra; do
  # RUN travels in the environment (sbatch exports it), so a user --export=ALL,LIMIT=5 keeps it.
  job=$(RUN="$script $config $precision $extra" sbatch --parsable ${DEP[@]+"${DEP[@]}"} "$@" HPC/exp/headline_one.sbatch)
  JOBS+=("$job")
  echo "  $job  $config $precision $extra"
done < <(grep -Ev '^[[:space:]]*(#|$)' "$RUNS")
# afterany: analyze whatever finished, even if one run failed (its results are reported missing).
post=$(sbatch --parsable --dependency=afterany:"$(IFS=:; echo "${JOBS[*]}")" HPC/exp/headline_post.sbatch)
echo "Submitted ${#JOBS[@]} single-GPU jobs and analysis job $post (runs after all of them end)."
echo "Watch: squeue -u \$USER    Logs: HPC/logs/cv-hl-one-<jobid>.out, HPC/logs/cv-hl-post-$post.out"
