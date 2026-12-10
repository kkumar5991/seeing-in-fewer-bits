#!/usr/bin/env bash
# Personal Cloud Bursting environment. Never inherit the legacy account or request L4s.
export ACCOUNT=csci_ga_3033_91-2026fa
export SCRATCH=${SCRATCH:-/scratch/sk13001}
[[ "$USER" == sk13001 ]] || { echo 'This launcher is for sk13001 only' >&2; exit 2; }
export SIF=${SIF:-/share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif}
export OVERLAY=${OVERLAY:-$SCRATCH/CVProject/cv_env/overlay-15GB-500K.ext3}
export REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source HPC/config.sh
export ACCOUNT=csci_ga_3033_91-2026fa
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
