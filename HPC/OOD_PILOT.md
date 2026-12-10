# Personal A100 pilot

Use NYU Cloud Bursting OOD, signed in as your own user. This launcher explicitly
uses `csci_ga_3033_91-2026fa`, `n2c48m24` for preparation, and
`c12m85-a100-1` for inference. Legacy scripts still have the original team's
account defaults; use this launcher for this pilot.

First inspect your scratch quota, available container image, overlay, and model
cache. Set `SCRATCH`, `SIF`, and `OVERLAY` to your own existing locations as needed
by `HPC/config.sh`. Do not mount an overlay writable while another job uses it.
If setup is needed, submit `HPC/setup_env.sh` with an explicit
`--account=csci_ga_3033_91-2026fa --partition=n2c48m24` override.

From your own clone of branch `exp/ood-a100-pilot`, in an OOD terminal:

```bash
bash HPC/submit_ood_pilot.sh
# After the five-question check succeeds, complete the same 100-question set:
LIMIT=100 bash HPC/submit_ood_pilot.sh
```

Wait for the first pilot to finish before launching the full pilot. The GPU job
depends on successful CPU preparation and runs offline, with a 30-minute limit
(at most 0.5 allocated GPU-hours per run). Outputs are isolated in
`outputs/exp_ood_pilot_qwen25vl7b`; existing pilot/main results are not reused.
The five-question check is an infrastructure check, not an accuracy estimate.

Check Slurm state and exit code, all three precision outputs, quantized-layer
audits, peak VRAM, latency, and the summary. Record the commit, job IDs, GPU name,
and environment versions with results. Do not claim model validation from a
CUDA-only smoke check. Use CPU sessions for downloads; release idle GPU sessions.

Next experiments should use separate branches and output directories:

1. Component ablations: reproduce full NF4, vision-only NF4, and language-only
   NF4 on matched questions; audit actual quantized modules before comparison.
2. A100 throughput: compare precisions at batch sizes 1/4/8/16 with warmup,
   synchronized timing, memory measurements, and answer agreement checks.
3. Routing: compare accuracy and measured end-to-end cost at matched budgets,
   including both low-precision execution and rerun cost. Select policies on
   validation data and evaluate once on the held-out test fold.

Use small commits and push each completed chunk. Open a PR per completed
experiment with validation and results; do not merge into main automatically.
