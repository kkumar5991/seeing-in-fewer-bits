# A100 resolution and net-gain routing experiment plan

Branch: `exp/a100-resolution-routing`, based directly on main `b4ca2c9`.
The smoke branch is not merged. Shared inference/scoring modules are unchanged.

## Questions and design

1. Does quantization placement interact with image resolution? Run both Qwen2.5-VL-7B
   and Qwen3-VL-8B at 256, 512 and 1024 maximum visual tokens, with the same minimum
   of 256. These are caps, not guaranteed exact token counts; report actual input tokens.
   Four placements: BF16 reference, uniform NF4, vision BF16/language NF4, and
   vision NF4/language BF16. Output head remains BF16. This is 24 paired cells,
   each over the canonical 2,984-question manifest (71,616 answers total).
   Controls are rerun in the same environment; do not mix old timings into this matrix.
2. Does signed-gain training improve routing compared with binary sensitivity labels?
   At 1024 tokens, use the new NF4 and BF16 outputs. Compare binary classification
   selected by validation PR-AUC, the same classifier selected by validation routing
   gain, and signed-delta regression selected by validation routing gain. This
   separates changing the target from changing model selection. Feature ablations:
   confidence; confidence + question length/input length; those plus 32-PC hidden
   state. No dataset or annotation-derived capability inputs. Linear and tree models,
   strengths 0.1/1/10, fixed seed 0. This does not establish seed robustness.

## Analysis fixed before results

All models fit on train, selected on val, and reported on the image-disjoint test
fold. Resolution results report same-question paired effects per dataset and overall,
and the difference in quantization loss between the 1024 and 256 caps. Positive
loss means BF16 outperforms the variant. CIs use 2,000 paired image-cluster bootstrap
resamples. Resolution contrasts are exploratory with pointwise intervals, not
familywise significance claims. Router primary contrast: confidence + question features,
signed gain versus binary/AP at 20% escalation. Other features and 10/30% budgets
are exploratory. Report harmful escalations and validation-fixed deployed thresholds.
Offline cascade latency sums are not live serving benchmarks or speedup claims.

Main already covers whole-component ablations at one resolution, MMVP/CV-Bench,
ChartQA/HallusionBench, and batched throughput. This suite adds resolution interactions
and the signed-gain objective; it does not claim novel quantization algorithms or
literature priority. A100 NF4 can be slower than BF16; retain that result if observed.

## Preparation and budget

Use own login sk13001, account csci_ga_3033_91-2026fa, Cloud Bursting OOD only.
CPU preparation builds main after pilot and checks both canonical fingerprints,
image presence and fold isolation. Any mismatch fails the dependency chain; do not
silently substitute a different cohort. Model downloads happen on CPU.

`bash HPC/exp/submit_resolution.sh` submits preparation -> eight model/placement restart
checks -> 24 GPU cells -> CPU analyses. At most two A100s concurrently. Each full
cell has a one-hour limit; the initial matrix is capped at 24 GPU-hours plus at
most 160 GPU-minutes of restart checks. Up to two cooperative timeout requeues per
cell may increase the cap to 72 GPU-hours (well below the stated 300-hour allocation,
but prior account usage must still be checked). Scheduler preemption/requeue policy
is external and may impose different limits. Do not submit duplicate arrays.

## Checkpoint and restart guarantees

Each completed question and hidden vector is serialized together to a temporary
file, fsynced, atomically renamed, and its directory fsynced. Resume reads only
committed JSON records. A hard kill loses at most the active question. Identity
includes config, complete selected manifest contents, core code hashes, and package
versions. Incompatible runs fail rather than mixing results. An advisory filesystem
lock rejects simultaneous writers to the same cell. Final JSONL and features are
derived from committed records and completion is marked last.

Slurm gives a 120-second warning. A sentinel requests Python stop after its active
question; exit 75 allows bounded requeue. `--requeue` alone does not promise automatic
restart after every GCP termination. Inspect sacct; failed/preempted cells can be
resubmitted with the same array indices and identity. Completed cells skip model
loading. Checkpoints live on persistent scratch, not node-local /tmp. Scratch is
not a backup; export compact results regularly and preserve feature/checkpoint
archives separately when long-term retention is needed.

Restart checks stop after one committed question, resume to three, then rerun to
verify completion is a no-op. Unit tests cover partial temporary files, mismatched
identity, corruption, non-finite features, placement audits and validation-only
selection. Router training caches each completed candidate; an interrupted fit may
repeat that candidate but retains completed candidates.

## Artifacts

- `outputs/exp_resolution/<model>_t<cap>_<placement>/`: predictions, metadata,
  complete marker; private checkpoint records/features.
- `outputs/exp_resolution_analysis/`: paired effects, interactions, resource tables.
- `outputs/exp_net_gain_<model>/`: selected candidates, held-out predictions,
  matched budgets, deployed thresholds, objective comparisons.
- `HPC/logs/`: job logs and stop sentinels (not tracked).

Commit and push code in chunks. Open a PR when this experiment work is complete;
leave main and its recorded outputs unchanged.
