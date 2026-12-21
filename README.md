# Seeing in Fewer Bits

Quantization sensitivity and adaptive precision for visual question answering (NYU Computer Vision, Fall 2026).

We measure how post-training quantization (16-bit, LLM.int8(), NF4) affects a compact VLM
(`Qwen2.5-VL-7B-Instruct`; `Qwen3-VL-8B-Instruct` as a second model) across VQA capabilities, then test whether image-question representations
can predict which queries need higher precision, and route them accordingly.

- **RQ1:** How does low-bit quantization affect different VQA capabilities?
- **RQ2:** Can quantization sensitivity be predicted well enough to improve query-level precision routing?

Team: Kishlay Kumar, Manav Hemal Parikh, Vedant Pandya, Vraj Thakkar.

## Layout

```
configs/common.yaml       prompt, decoding, quantization (shared by every run)
configs/models/           model id + visual token budget per model
configs/pilot*.yaml       100-question pilot (data/pilot), one config per model
configs/main*.yaml        ~3k-question main set (data/main) with train/val/test folds, one config per model
src/fewerbits/
  data.py                 GQA / VQAv2 / TextVQA adapters -> one record schema; provisional capability labels
  model.py                load at 16bit / int8 / nf4, audit quantized modules, greedy answering + timing,
                          answer confidence (token log-probs) and final-token hidden state for the router
  config.py               YAML configs with `base:` inheritance (python -m fewerbits.config CONFIG key)
  features.py             shard store for hidden-state features (load_features(outputs_dir, precision))
  sampling.py             quota-based stratified sampling, image-grouped train/val/test folds
  scoring.py              official VQA normalization, VQA consensus accuracy, GQA exact match
  results.py              load scored outputs; paired deltas, image-clustered bootstrap CIs, Holm
  routing.py              routing curves (exact under ties), budget bootstrap, router features/models
  mechanism.py            hooks on the vision module: capture / swap / perturb the visual tokens
scripts/
  build_pilot_set.py      sample questions once; save original image bytes + manifest.jsonl
  build_main_set.py       main set from full splits: per-capability quotas + folds -> data/main/
  restore_set.py          restore a set's images from its manifest (same questions, no resampling)
  exp/run_mechanism.py    experiment 1: swap visual tokens between 16-bit and nf4, matched noise
  exp/analyze_mechanism.py  interaction, noise amplification, drift -> outputs/mechanism/
  run_inference.py        one precision per process -> outputs/<precision>.jsonl + .meta.json
                          + features/<precision>/shard_*.npz
  summarize.py            per-dataset/capability scores, paired deltas with bootstrap CIs, resources
  analyze_rq1.py          RQ1 across models: per-capability deltas + figure, answer transitions,
                          sensitivity by confidence, resources -> outputs/rq1/
  train_router.py         RQ2: nf4 -> 16bit sensitivity router, feature ablation, routing vs
                          baselines on the test fold -> outputs/rq2_<model>_nf4/
  label_audit.py          sample questions per capability label for hand-checking; summarize marks
  analyze_components.py   which component's quantization causes the nf4 loss (vision tower vs
                          language model), per capability -> outputs/components/
  run_pilot.sh            all of the above
tests/                    scoring, confidence, feature-store, config, sampling, results, routing, label tests (CPU only)
HPC/                      NYU HPC: env setup, Slurm jobs (1-GPU and 2-GPU)
```

Results are tracked in `outputs/`: every model answer (`*.jsonl`), run settings (`*.meta.json`), and the analysis
tables. Images, model weights, and hidden-state features are not tracked.

`data/main/manifest.jsonl` is the exact main question set (2,984 questions with folds). To restore its images:

```bash
python scripts/restore_set.py --config configs/main.yaml --manifest data/main/manifest.jsonl
```

`HPC/` holds the NYU HPC setup and Slurm scripts; see [HPC/README.md](HPC/README.md).

## Setup

int8/nf4 inference uses bitsandbytes and needs a **CUDA GPU** (NYU HPC, Colab, etc.).
Sampling, scoring, summaries, and tests run on any machine.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Week 1 pilot

```bash
bash scripts/run_pilot.sh            # or run the steps individually:
python scripts/build_pilot_set.py    # ~100 questions -> data/pilot/
python scripts/run_inference.py --precision 16bit
python scripts/run_inference.py --precision int8
python scripts/run_inference.py --precision nf4
python scripts/summarize.py          # -> outputs/pilot_qwen25vl7b/summary.md, scored.csv
```

Use `--limit 5` on `run_inference.py` for a quick check. Interrupted runs resume where they stopped.

What the pilot should tell us:
- whether the 7B/8B models fit in GPU memory at 16-bit with the chosen visual token budget (otherwise switch to a smaller VLM for the whole study)
- per-question latency at each precision, which sets the budget for the 1,500–2,500-question main run
- which linear layers bitsandbytes actually converted (see the `.meta.json` files), so higher-precision exceptions can be documented
- whether the scoring pipeline produces sane numbers (Qwen2.5-VL-7B reports roughly 85 TextVQA val at full resolution; expect a bit lower with our pixel cap)

## RQ1 analysis

Runs on any machine (no GPU) from the run outputs plus the set's `manifest.jsonl` (images not needed):

```bash
python scripts/analyze_rq1.py        # main set, both models -> outputs/rq1/rq1.md + CSVs + figure
python scripts/analyze_rq1.py --configs configs/pilot.yaml configs/pilot_qwen3vl8b.yaml --out outputs/rq1_pilot
```

Delta = accuracy at 16bit minus accuracy at int8/nf4 (positive = quantization hurt), on all folds. CIs come
from a paired bootstrap over images, so questions that share an image are resampled together.

## RQ2 routing

```bash
python scripts/train_router.py       # Qwen3-VL-8B, nf4 -> 16bit -> outputs/rq2_qwen3-vl-8b_nf4/rq2.md
```

Every question is answered at nf4; a router scores it from the nf4 run (answer confidence, final-token
hidden state) and question metadata, and the top b% go to 16bit. Label: 16bit scores higher than nf4.
Routers (logistic regression, gradient-boosted trees, per feature set) are fit on train and selected on
val PR-AUC; test reports routed accuracy at matched budgets against random, question type, nf4
confidence, and oracle routing, with paired bootstrap CIs over images.

## Data sources

Hugging Face mirrors from lmms-lab (now under `lmms-lab-encoder`), images stored in-dataset:

| Dataset | HF path | Split | Metric |
|---|---|---|---|
| GQA | `lmms-lab-encoder/GQA` (`testdev_balanced_*`) | testdev | exact match |
| VQAv2 | `lmms-lab-encoder/VQAv2` | validation | VQA consensus accuracy |
| TextVQA | `lmms-lab-encoder/textvqa` | validation | VQA consensus accuracy |

## Roadmap

| Week | Milestone |
|---|---|
| 1 | Related work; pilot model, quantization, scoring, memory, runtime |
| 2 | Stratified subset, audited capability labels, image-grouped 60/20/20 splits |
| 3 | Paired precision runs; capability-level deltas, answer transitions, latency, memory |
| 4 | Sensitivity predictor; heuristic and learned routing on validation |
| 5 | Held-out routing eval, ablations, error analysis, demo |
| 6+ | Optional: component-wise quantization (`quantization.skip_modules`) |
| Final | Report, figures, reproducibility package, agent log, presentation |

## License

MIT; see [LICENSE](LICENSE).

## References

- Li et al. *MBQ: Modality-Balanced Quantization for Large Vision-Language Models.* CVPR 2025. [arXiv:2412.19509](https://arxiv.org/abs/2412.19509)
- Das et al. *Towards Understanding Best Practices for Quantization of Vision-Language Models.* 2026. [arXiv:2601.15287](https://arxiv.org/abs/2601.15287)
- Hudson & Manning. *GQA.* CVPR 2019. [arXiv:1902.09506](https://arxiv.org/abs/1902.09506)
- VQA Team. [VQAv2 evaluation](https://visualqa.org/evaluation.html)
- Singh et al. *Towards VQA Models That Can Read.* CVPR 2019. [arXiv:1904.08920](https://arxiv.org/abs/1904.08920)
