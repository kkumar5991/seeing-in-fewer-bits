#!/bin/bash
# One-time setup: Miniforge + project deps into the overlay, then run the tests.
# Safe to re-run (skips Miniforge if already installed, pip upgrades in place).
#
# Either submit it as a CPU job (no GPU hours):       sbatch HPC/setup_env.sh
# or run it inside a CPU interactive session:         bash HPC/setup_env.sh
# Run from the repo root ($SCRATCH/CVProject/seeing-in-fewer-bits). Close any shell that has the overlay mounted first.
#SBATCH --job-name=cv-setup
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=HPC/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source HPC/config.sh

for f in "$SIF" "$OVERLAY"; do
  [[ -e "$f" ]] || { echo "Missing $f. Fix the path in HPC/config.sh." >&2; exit 1; }
done
echo "Repo $REPO_DIR | image $SIF | overlay $OVERLAY"

# 1) Miniforge into /ext3, and /ext3/env.sh (sourced by every job and interactive session).
singularity exec --overlay "$OVERLAY:rw" "$SIF" /bin/bash -s <<'EOF'
set -euo pipefail
if [[ ! -x /ext3/miniforge3/bin/python ]]; then
  echo "Installing Miniforge into /ext3/miniforge3"
  installer="$SCRATCH/.cache/Miniforge3-Linux-x86_64.sh"
  mkdir -p "$(dirname "$installer")"
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O "$installer"
  bash "$installer" -b -p /ext3/miniforge3
  rm -f "$installer"
else
  echo "Miniforge already in /ext3/miniforge3"
fi
cat > /ext3/env.sh <<'ENV'
#!/bin/bash
unset -f which
source /ext3/miniforge3/etc/profile.d/conda.sh
export PATH=/ext3/miniforge3/bin:$PATH
export HF_HOME=${HF_HOME:-$SCRATCH/hf_cache}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$SCRATCH/.cache/pip}
ENV
EOF

# 2) Project + deps (torch/torchvision come from PyPI with their own CUDA runtime).
pin=${TRANSFORMERS_PIN:+"transformers==$TRANSFORMERS_PIN"}
run_in_env --rw "pip install -q --upgrade pip && pip install -q -e '.[dev]' $pin"

# 3) Check.
run_in_env "python -c 'import torch, torchvision, transformers, bitsandbytes as bnb; \
print(\"torch\", torch.__version__, \"| cuda\", torch.version.cuda, \"| torchvision\", torchvision.__version__, \
\"| transformers\", transformers.__version__, \"| bitsandbytes\", bnb.__version__)'"
run_in_env "python -m pytest -q -p no:cacheprovider"
echo "Setup complete. Overlay usage:"
run_in_env "df -h /ext3 | tail -1"
