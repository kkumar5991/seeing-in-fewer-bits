# Running on NYU HPC (Cloud Bursting)

- **Account:** `csci_ga_2271-2026fa`, 300 GPU hours. Coursework must not run on Torch.
- **GPU partitions:** `c12m85-a100-1` (1 × A100 40 GB) and `c24m170-a100-2` (2 × A100, two models side by side). **CPU partition:** `n2c48m24` for setup and downloads.
- **Pilot models:** Qwen2.5-VL-7B (`configs/pilot.yaml`) and Qwen3-VL-8B (`configs/pilot_qwen3vl8b.yaml`). Both use the same questions and settings; results go to `outputs/pilot_qwen25vl7b/` and `outputs/pilot_qwen3vl8b/`.
- **Layout:**

  | Path | What |
  |---|---|
  | `$SCRATCH/CVProject/seeing-in-fewer-bits/` | this repo (git clone) |
  | `$SCRATCH/CVProject/cv_env/overlay-15GB-500K.ext3` | conda env, mounted at `/ext3` |
  | `$SCRATCH/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif` | container image |
  | `$SCRATCH/hf_cache` | Hugging Face models + datasets |

  To change a path, edit `HPC/config.sh`. The repo path is detected automatically.

| File | Purpose |
|---|---|
| `config.sh` | Paths, cache locations, the `SINGULARITY_*` dirs, and the `run_in_env` helper |
| `setup_env.sh` | One-time setup: Miniforge into the overlay, writes `/ext3/env.sh`, `pip install -e .`, tests. Works with `sbatch` or `bash` |
| `prepare_pilot.sbatch` | CPU job: samples the pilot questions and downloads the model weights (one or more configs) |
| `pilot.sbatch` | 1-GPU job: one model at 16bit → int8 → nf4, then the summary. Also logs GPU utilization |
| `pilot_2gpu.sbatch` | 2-GPU job: both models at once, one per GPU, each 16bit → int8 → nf4 + summary |
| `submit_pilot.sh` / `submit_pilot_2gpu.sh` | Submit prepare, then the matching GPU job (which runs only if prepare succeeds) |

**About the `SINGULARITY_*` exports:** Singularity keeps its temp and cache files in `/tmp` and `$HOME`, both small. It needs them when pulling or building images, or when it can't FUSE-mount a `.sif` and unpacks it instead. Pointing them at `$SCRATCH` prevents "no space left on device". `config.sh` sets them for every job. For interactive shells, export them yourself (see step 2).

---

## 1. Get the code

```bash
cd $SCRATCH/CVProject
git clone git@github.com:kkumar5991/seeing-in-fewer-bits.git
cd seeing-in-fewer-bits
```

If the cluster has no GitHub SSH key yet:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ""
cat ~/.ssh/id_ed25519.pub
ssh -T git@github.com
```

Add the printed key at GitHub → Settings → SSH and GPG keys before running `ssh -T`. To pick up later code changes, run `git pull`.

## 2. One-time environment setup

**First, close any shell that has the overlay mounted.** A `:rw` mount fails while anything else has it open, including your `:ro` interactive session.

**Option A: as a CPU job.** This uses no GPU hours.

```bash
cd $SCRATCH/CVProject/seeing-in-fewer-bits
sbatch HPC/setup_env.sh
tail -f HPC/logs/cv-setup-<jobid>.out
```

**Option B: by hand.** These are the same steps the script runs.

```bash
srun --account=csci_ga_2271-2026fa --partition=n2c48m24 --cpus-per-task=8 --mem=16G --time=01:00:00 --pty /bin/bash

export SINGULARITY_TMPDIR=$SCRATCH/.singularity_tmp
export SINGULARITY_CACHEDIR=$SCRATCH/.singularity_tmp/cache
export SINGULARITY_LOCALCACHEDIR=$SCRATCH/.singularity_tmp/localcache
singularity exec --overlay $SCRATCH/CVProject/cv_env/overlay-15GB-500K.ext3:rw \
  $SCRATCH/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif /bin/bash

# --- inside the container ---
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O $SCRATCH/miniforge.sh
bash $SCRATCH/miniforge.sh -b -p /ext3/miniforge3 && rm $SCRATCH/miniforge.sh
cat > /ext3/env.sh <<'EOF'
#!/bin/bash
unset -f which
source /ext3/miniforge3/etc/profile.d/conda.sh
export PATH=/ext3/miniforge3/bin:$PATH
export HF_HOME=${HF_HOME:-$SCRATCH/hf_cache}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$SCRATCH/.cache/pip}
EOF
source /ext3/env.sh
cd $SCRATCH/CVProject/seeing-in-fewer-bits
pip install -e ".[dev]" transformers==4.57.1
python -c "import torch, transformers, bitsandbytes; print(torch.__version__, transformers.__version__, bitsandbytes.__version__)"
pytest -q            # expect 21 passed
exit                 # leave the container
exit                 # release the CPU node
```

**Afterwards, for an interactive shell**, mount `:ro` and source the env:

```bash
singularity exec --nv --overlay $SCRATCH/CVProject/cv_env/overlay-15GB-500K.ext3:ro \
  $SCRATCH/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif /bin/bash
source /ext3/env.sh
```

**To install another package later:** with no jobs running and no shells open, run `source HPC/config.sh && run_in_env --rw "pip install <pkg>"`.

## 3. Pilot

Run everything from the repo root, `$SCRATCH/CVProject/seeing-in-fewer-bits`.

**On the 2-GPU partition** (both models at once; this queue is often shorter than the 1-GPU one):

```bash
bash HPC/submit_pilot_2gpu.sh --export=ALL,LIMIT=5   # quick check: 5 questions per precision per model
squeue -u $USER
tail -f HPC/logs/cv-pilot2-<jobid>.out                # overview: which GPU runs which model, OK/FAILED
tail -f HPC/logs/cv-pilot2-<jobid>-pilot.out          # Qwen2.5-VL-7B progress
tail -f HPC/logs/cv-pilot2-<jobid>-pilot_qwen3vl8b.out  # Qwen3-VL-8B progress
sbatch HPC/pilot_2gpu.sbatch                          # full pilot (data + weights cached by now)
```

Both GPUs start together, so neither idles. If one model fails, the other keeps going, and the overview log shows the last lines of the failed one. A 2-GPU job costs 2 GPU-hours per hour.

**On the 1-GPU partition** (one model per job; the default is Qwen2.5-VL-7B):

```bash
bash HPC/submit_pilot.sh --export=ALL,LIMIT=5                                # quick check, Qwen2.5-VL-7B
CONFIG=configs/pilot_qwen3vl8b.yaml bash HPC/submit_pilot.sh --export=ALL,LIMIT=5   # quick check, Qwen3-VL-8B
tail -f HPC/logs/cv-pilot-<jobid>.out
```

Don't run the 1-GPU and 2-GPU jobs on the same model at the same time: both would append to the same output file. One after the other is fine, because finished questions are skipped. If both are queued, cancel whichever is still waiting once the other starts (`scancel <jobid>`).

**Check:**
- all three precisions finish, for each model;
- answers are short;
- `outputs/pilot_*/int8.meta.json` and `nf4.meta.json` show `Linear8bitLt` / `Linear4bit` under `"language"`;
- `"feature_module"` ends in `.norm`.

**Full pilot.** Data and weights are already cached, so submit the GPU job alone: `sbatch HPC/pilot_2gpu.sbatch`, or `sbatch HPC/pilot.sbatch` (add `--export=ALL,CONFIG=configs/pilot_qwen3vl8b.yaml` for the other model).

The 5 quick-check answers are reused. The job resumes after a requeue, and a SIGTERM flushes buffered rows first.

**Results** in `outputs/pilot_qwen25vl7b/` and `outputs/pilot_qwen3vl8b/`:
- `summary.md`
- `scored.csv`
- `<precision>.jsonl`, with predictions and confidence
- `<precision>.meta.json`, with memory, footprint and the module audit
- `features/<precision>/`, with hidden states

`HPC/logs/gpu-util-<jobid>.csv` has GPU utilization once a minute (per GPU index on the 2-GPU job). If it sits low for long stretches, the 20-minute idle shutdown could hit the main run.

**Bring results to your laptop:** `cd $SCRATCH/CVProject/seeing-in-fewer-bits && tar czf pilot_results.tgz outputs/pilot_* data/pilot/manifest.jsonl`, then download the archive through OOD Files.

## Watching the budget

```bash
sacct -X -u $USER -A csci_ga_2271-2026fa -S 2026-09-01 --format=JobID,JobName%15,Partition%16,State,Elapsed
```

Slurm charges allocated wall time. Keep `--time` tight and do downloads on `n2c48m24`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `failed to open overlay ... rw` / "in use" | Something has the overlay mounted (a job or your shell). Close it and retry |
| `/ext3/env.sh: No such file` | Setup hasn't run yet, or the overlay path in `config.sh` is wrong |
| `HF_HUB_OFFLINE` / file not found in `pilot.sbatch` | Model not cached. Re-run `sbatch HPC/prepare_pilot.sbatch` |
| Job fails instantly with no log file | `HPC/logs/` is missing (submit from the repo root, or `mkdir -p HPC/logs`) |
| NVIDIA warnings on CPU jobs | Harmless: `run_in_env` always passes `--nv` |
| `no space left on device` from singularity | The `SINGULARITY_*` exports are missing in this shell |
| CUDA OOM at 16bit | Lower `max_pixels` in the config (unlikely on 40 GB: the 7B/8B models need ~17 GB at 16bit) |
| `qwen3_vl` not recognized / `Qwen3VL...` import error | The env still has transformers < 4.57. Re-run `sbatch HPC/setup_env.sh` |
