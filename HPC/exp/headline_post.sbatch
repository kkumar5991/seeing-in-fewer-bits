#!/bin/bash
# CPU job after the --split runs: the post-run step, $POST (default HPC/exp/headline_post.sh).
#SBATCH --job-name=cv-hl-post
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=HPC/logs/%x-%j.out
#SBATCH --requeue

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
bash "${POST:-HPC/exp/headline_post.sh}"
