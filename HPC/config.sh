# Shared settings for NYU HPC (Cloud Bursting). Sourced by every script in HPC/.
# Layout on the cluster:
#   $SCRATCH/CVProject/seeing-in-fewer-bits/             this repo (git clone)
#   $SCRATCH/CVProject/cv_env/overlay-15GB-500K.ext3     conda env, mounted at /ext3
#   $SCRATCH/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif   container image
#   $SCRATCH/hf_cache                                    Hugging Face models + datasets
# Override any path by exporting it before submitting, e.g. OVERLAY=... sbatch --export=ALL ...

export ACCOUNT=${ACCOUNT:-${SLURM_JOB_ACCOUNT:-csci_ga_2271-2026fa}}
# Repo root = the folder above HPC/, wherever the repo was cloned.
export REPO_DIR=${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export SIF=${SIF:-$SCRATCH/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif}
export OVERLAY=${OVERLAY:-$SCRATCH/CVProject/cv_env/overlay-15GB-500K.ext3}

# transformers version the code was tested against (CPU, tiny Qwen2.5-VL and Qwen3-VL). Empty = latest.
# Qwen3-VL needs >=4.57.
export TRANSFORMERS_PIN=${TRANSFORMERS_PIN:-4.57.1}

# Caches on $SCRATCH, not $HOME (small quota) or the 15 GB overlay.
export HF_HOME=$SCRATCH/hf_cache
export PIP_CACHE_DIR=$SCRATCH/.cache/pip

# Singularity's temp/cache dirs default to /tmp and $HOME, both small. They are used when
# pulling/building images, or when the .sif can't be FUSE-mounted and gets unpacked instead.
# Without these, that fallback fails with "no space left on device".
export SINGULARITY_TMPDIR=$SCRATCH/.singularity_tmp
export SINGULARITY_CACHEDIR=$SCRATCH/.singularity_tmp/cache
export SINGULARITY_LOCALCACHEDIR=$SCRATCH/.singularity_tmp/localcache
mkdir -p "$SINGULARITY_TMPDIR" "$SINGULARITY_CACHEDIR" "$SINGULARITY_LOCALCACHEDIR" \
         "$HF_HOME" "$PIP_CACHE_DIR" "$REPO_DIR/HPC/logs"

# Run a command inside the container with the conda env active, from the repo root.
#   run_in_env [--rw] <command...>
# Default :ro so several jobs can share the overlay. --rw only for installing packages, and
# only when nothing else (no job, no interactive shell) has the overlay mounted.
# No --fakeroot: it breaks the FUSE mount on this cluster.
run_in_env() {
  local mode=ro
  if [[ "${1:-}" == "--rw" ]]; then mode=rw; shift; fi
  singularity exec --nv --overlay "$OVERLAY:$mode" "$SIF" \
    /bin/bash -c "source /ext3/env.sh && cd '$REPO_DIR' && $*"
}
