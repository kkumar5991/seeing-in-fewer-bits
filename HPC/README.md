# Running on NYU HPC (Cloud Bursting)

- **Account:** `csci_ga_2271-2026fa`, 300 GPU hours. Coursework must not run on Torch.
- **GPU partitions:** `c12m85-a100-1` (1 × A100 40 GB) and `c24m170-a100-2` (2 × A100, two models side by side). The main study ran on these. Also `g2-standard-12` (1 × L4 24 GB) and `g2-standard-24` (2 × L4), used for the side experiments. **CPU partition:** `n2c48m24` for setup and downloads.
- **Models:** Qwen3-VL-8B (primary) and Qwen2.5-VL-7B (RQ1 comparison), with the same questions and settings.
- **Question sets:**

  | Set | Configs | Questions | Results |
  |---|---|---|---|
  | pilot (done 11/30) | `pilot.yaml` (7B), `pilot_qwen3vl8b.yaml` | 100 | `outputs/pilot_qwen25vl7b/`, `outputs/pilot_qwen3vl8b/` |
  | main | `main.yaml` (8B), `main_qwen25vl7b.yaml` | ~3,000, with train/val/test folds | `outputs/main_qwen3vl8b/`, `outputs/main_qwen25vl7b/` |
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
| `prepare.sbatch` | CPU job: builds the question set (the config's `data.builder`) and downloads the model weights |
| `run_2gpu.sbatch` | 2-GPU job: every (model, precision) run as a queue over both GPUs, then the summaries. Also logs GPU utilization |
| `submit_2gpu.sh pilot\|main` | Submits prepare, then the 2-GPU job (which runs only if prepare succeeds) |
| `pilot.sbatch` / `submit_pilot.sh` | 1-GPU alternative: one model, 16bit → int8 → nf4, then the summary |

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

## 3. Runs

Run everything from the repo root, `$SCRATCH/CVProject/seeing-in-fewer-bits`. The 2-GPU partition's queue is usually shorter, and a 2-GPU job costs 2 GPU-hours per hour.

### Main set (~3,000 questions × 3 precisions × 2 models, ~2 h)

```bash
bash HPC/submit_2gpu.sh main --export=ALL,LIMIT=5   # builds data/main (CPU), then 5 questions per run
squeue -u $USER
cat data/main/README.md                              # once prepare is done: questions per capability and fold
tail -f HPC/logs/cv-main-<jobid>.out                 # overview: which GPU runs what, done/FAILED, minutes
CONFIGS="configs/main.yaml configs/main_qwen25vl7b.yaml" sbatch --job-name=cv-main --time=04:00:00 HPC/run_2gpu.sbatch
```

- **Prepare job:** downloads ~8 GB of parquet files on the CPU partition (VQAv2 validation is 6.9 GB), then saves ~3,000 images to `data/main/images/`. Pilot questions are excluded.
- **Quick check:** the 5-question runs are reused by the full run.
- **Full run:** the last command submits just the GPU job, since data and weights are cached by then. It takes about 2 h.
- **How the queue works:** the six runs are queued longest first (int8, nf4, 16bit). Each GPU takes the next run as soon as it finishes the last, so both stay busy until the end.
- **Preemption:** a requeued job skips finished runs without loading the model and resumes unfinished ones per question.
- **Per-GPU logs:** the full output for each GPU is in `HPC/logs/cv-main-<jobid>-gpu0.out` and `-gpu1.out`.

### Pilot (done)

`bash HPC/submit_2gpu.sh pilot` reruns it. Finished runs are skipped.

### On the 1-GPU partition

`pilot.sbatch` runs one config at 16bit → int8 → nf4, with a 1 h limit:

```bash
bash HPC/submit_pilot.sh --export=ALL,LIMIT=5                                        # Qwen2.5-VL-7B pilot
CONFIG=configs/main.yaml bash HPC/submit_pilot.sh --time=03:00:00                     # main set, Qwen3-VL-8B only
```

Don't run a 1-GPU and a 2-GPU job on the same config at the same time, because both would append to the same output file. One after the other is fine, because finished questions are skipped.

### What to check

- all runs finish, for each model;
- answers are short;
- `int8.meta.json` and `nf4.meta.json` show `Linear8bitLt` / `Linear4bit` under `"language"`;
- `"feature_module"` ends in `.norm`.

### Results

Each output folder has:
- `summary.md`
- `scored.csv`
- `<precision>.jsonl`, with predictions and confidence
- `<precision>.meta.json`, with memory, footprint and the module audit
- `features/<precision>/`, with hidden states

`HPC/logs/gpu-util-<jobid>.csv` has GPU utilization once a minute, per GPU.

**Bring results to your laptop:**

```bash
cd $SCRATCH/CVProject/seeing-in-fewer-bits
tar czf main_results.tgz outputs/main_* data/main/manifest.jsonl data/main/README.md HPC/logs/cv-main-*
```

Then download the archive through OOD Files. The images stay on the cluster, so add `data/main/images` to the archive only if you need them locally (for the error-analysis figures).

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
| `HF_HUB_OFFLINE` / file not found in `pilot.sbatch` | Model not cached. Re-run `CONFIGS=<config> sbatch HPC/prepare.sbatch` |
| Job fails instantly with no log file | `HPC/logs/` is missing (submit from the repo root, or `mkdir -p HPC/logs`) |
| NVIDIA warnings on CPU jobs | Harmless: `run_in_env` always passes `--nv` |
| `no space left on device` from singularity | The `SINGULARITY_*` exports are missing in this shell |
| CUDA OOM at 16bit | Lower `max_pixels` in the config (unlikely on 40 GB: the 7B/8B models need ~17 GB at 16bit) |
| `WARNING: quotas not met` in the prepare log | Fewer questions of that capability than the quota (after `max_per_image`). Lower the quota in `configs/main.yaml`, delete `data/main/`, re-run prepare |
| `qwen3_vl` not recognized / `Qwen3VL...` import error | The env still has transformers < 4.57. Re-run `sbatch HPC/setup_env.sh` |
