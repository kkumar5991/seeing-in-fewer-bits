# Extra experiments

The main study is done: 2,984 questions × {Qwen3-VL-8B, Qwen2.5-VL-7B} × {16bit, int8, nf4} on
A100s. These three experiments extend it. They must not change the main results, so read the
setup first. This file goes away once the results are in the report.

## Setup

- [ ] **Branch:** one branch per experiment, `exp/<name>`. Don't push to `main`; open a PR when done.
- [ ] **Code:** new scripts and configs only, under `scripts/exp/` and `configs/exp/`. Don't change
      shared modules in `src/fewerbits/`. If you need a hook there (e.g. a `--fold` filter), add it
      behind a new argument whose default keeps today's behaviour, and mention it in the PR.
- [ ] **Outputs:** write to `outputs/exp_<name>/` only. Never write to `outputs/main_*`.
- [ ] **Cluster:** your own clone in your own `$SCRATCH`; set it up as in [HPC/README.md](HPC/README.md).
- [ ] **GPUs:** `g2-standard-12` (1 × L4, 24 GB), `g2-standard-24` (2 × L4), `c12m85-a100-1`
      (1 × A100 40 GB), `c24m170-a100-2` (2 × A100). Same account (`csci_ga_2271-2026fa`) and same
      300 GPU-hour budget (~3 h used so far). Keep the GPUs busy: nodes idle for 20 min are shut
      down. Use `#SBATCH --requeue`.
- [ ] **Timing:** latency, memory and throughput are only comparable on the same GPU type, so name
      the GPU in every table.

## Data: rebuild it yourself, then check it is identical

Files can't be shared between accounts, so each of you builds the question sets in your own clone.
The main set excludes the pilot's questions, so the pilot set has to be built first. One CPU job
does both, in this order, and downloads both models:

```bash
CONFIGS="configs/pilot.yaml configs/main.yaml" sbatch HPC/prepare.sbatch
```

This downloads ~8 GB of dataset files plus ~33 GB of model weights into `$SCRATCH/hf_cache`.
Allow an hour or so, and check your scratch quota first.

- [ ] **Verify before running anything.** Your sets must be the exact same questions and folds as
      the main run, or nothing you measure can be paired with it:

      ```bash
      python3 - <<'EOF'
      import hashlib, json
      m = [json.loads(l) for l in open("data/main/manifest.jsonl")]
      print("main ", len(m), hashlib.sha256("\n".join(sorted(f"{r['uid']}\t{r['fold']}" for r in m)).encode()).hexdigest())
      p = [json.loads(l)["uid"] for l in open("data/pilot/manifest.jsonl")]
      print("pilot", len(p), hashlib.sha256("\n".join(sorted(p)).encode()).hexdigest())
      EOF
      ```

      Expected:

      ```
      main  2984 e71e448e2533fd437862561ac81950089bc4f695256a2ac12096d88bb550483f
      pilot 100 e2c86655e97e3ac6a9f764ee1c78cf0bea17229d1565467b2daa1e724902d303
      ```

- [ ] **Known mismatch (12/8):** Manav's rebuilt `data/main` (used for E2, E3 and the extra
      benchmarks) shares 2,944 of the 2,984 questions; 40 VQAv2 questions differ. Comparisons with
      the main run therefore use the 2,944 shared questions. New runs on the main set should still
      pass the check below.
- [ ] **If either value differs, stop** and lets discuss; don't run on a different set. The pilot
      is drawn with seeded shuffling from Hugging Face, so a different `datasets` version could
      change it, and with it the main set. Include the output of `pip show datasets` (inside the
      environment) when you report it.

## Tonight (12/8): headline runs

**Headline:** under nf4, the measurable loss comes from quantizing the **vision tower**. Keeping it at
16-bit recovers it (E2: Qwen3-VL-8B +1.0 pt overall [+0.3, +1.7], GQA attribute +3.0; Qwen2.5-VL-7B
TextVQA +1.0 [+0.2, +1.9]; see `outputs/components/components.md`). Tonight's runs test it from two
more sides. `git pull` first: the configs are new, and `scripts/exp/analyze_cv_vision.py` was fixed
(MMVP's nf4 drop was mostly a scoring artifact: +2.0 per question, +4.7 per pair, not +6.0).

- [ ] **R1. Reverse test: only the vision tower at nf4** (language model at 16-bit), main set, both models,
      2 × A100, ~20 min:

      ```bash
      CONFIGS="configs/exp/visiononly4_qwen3vl8b.yaml configs/exp/visiononly4_qwen25vl7b.yaml" PRECISIONS=nf4 \
        sbatch --job-name=cv-vis4 --time=01:00:00 HPC/run_2gpu.sbatch
      ```

      Check `outputs/exp_visiononly4_*/nf4.meta.json`: `linear_counts.language` must be plain `Linear` and
      `linear_counts.vision` must be `Linear4bit`. If the language layers were quantized too, stop and say so.
- [ ] **R2. MMVP + CV-Bench with the vision tower at 16-bit**, and the same benchmarks on Qwen2.5-VL-7B,
      1 × A100, ~10 min each (needs `data/cv_vision` from `HPC/exp/cv_vision_prepare.sbatch`):

      ```bash
      CONFIG=configs/exp/cv_vision16_qwen3vl8b.yaml  sbatch HPC/exp/cv_vision_nf4.sbatch
      CONFIG=configs/exp/cv_vision_qwen25vl7b.yaml   sbatch HPC/exp/cv_vision_16bit.sbatch
      CONFIG=configs/exp/cv_vision_qwen25vl7b.yaml   sbatch HPC/exp/cv_vision_nf4.sbatch
      CONFIG=configs/exp/cv_vision16_qwen25vl7b.yaml sbatch HPC/exp/cv_vision_nf4.sbatch
      ```

- [ ] **R3. New datasets** (optional, if someone has one ready): pick tasks the headline predicts will be
      hit (fine-grained perception, paired/adversarial images, small text). Run 16bit, nf4 and nf4 with
      `skip_modules: [visual]` on the same questions. Sanity check before reporting: if many answers
      "change" while accuracy doesn't move, the answer parsing is broken (that is what hid MMVP's and
      CV-Bench's scoring bugs).
- [ ] **Hand-off:** push the `outputs/exp_*` folders to your branch by early morning (no `features/`, no
      `HPC/logs/`; both are git-ignored, so don't force-add them). Kishlay's side runs
      `scripts/analyze_components.py` and `scripts/exp/analyze_cv_vision.py --variant ...` on them.

## Results from the main run

The main-run results are in the repo (`git pull`): per-question answers and timings in
`outputs/main_qwen3vl8b/` and `outputs/main_qwen25vl7b/` (`{16bit,int8,nf4}.jsonl` + `.meta.json`),
the RQ1 tables in `outputs/rq1/`, and the router scores and routing curves in `outputs/rq2_*/`.
Not in the repo: the hidden-state features (~260 MB; only needed to retrain the router, which
none of these experiments do) and `scored.csv` (rebuild with `scripts/summarize.py`). Treat the
tracked outputs as read-only; your own results go to `outputs/exp_<name>/`, which git ignores.

## E1. Does the nf4 → 16bit cascade pay off on a smaller GPU?

On an A100 the cascade is slower than always-16bit: 0.31 vs 0.20 s/question at a 20% routing
budget, because nf4 alone takes 0.28 s. The cascade should only pay off when 16bit doesn't fit.
Accuracy is already known from the main run, so this measures **latency and memory only**.

- [ ] Run on the Qwen3-VL-8B **test fold** (598 questions, `fold == "test"` in `data/main/manifest.jsonl`)
      at nf4 and 16bit:
  - [ ] **(a)** L4 as-is (`g2-standard-12`). 16bit should fit on its own (16.6 GiB peak on A100).
  - [ ] **(b)** L4 with GPU memory capped so 16bit no longer fits, e.g. `device_map="auto"` with
        `max_memory={0: "14GiB", "cpu": "60GiB"}`. Part of 16bit is offloaded to CPU memory; nf4 stays on the GPU.
  - [ ] **(c)** Optional: a real two-model cascade on `g2-standard-24`, with nf4 on one L4 and 16bit on
        the other. One L4 can't hold both (6.7 + 16.6 GiB).
- [ ] Record latency per question, peak memory and load time, plus the share of answers identical
      to the A100 run (`outputs/main_qwen3vl8b/{nf4,16bit}.jsonl`).
- [ ] Cascade cost at budget b = mean nf4 latency + (16bit latency of the routed questions) / n.
      Route by the router scores in `outputs/rq2_qwen3-vl-8b_nf4/test_predictions.csv`
      (`score_learned`; also `score_nf4_confidence`). Take accuracy from
      `outputs/rq2_qwen3-vl-8b_nf4/curve.csv`.
- [ ] **Deliverable:** a table and plot of accuracy vs seconds/question for always-nf4,
      always-16bit and the cascade at 10/20/30%, on each setup (a/b/c). Est. ~2 GPU-hours.

## E2. Is the nf4 damage in the vision tower or the language model?

Qwen3-VL-8B nf4 loses on GQA attribute (+3.3 pts) and existence (+4.0), and Qwen2.5-VL-7B nf4 on
TextVQA reading (+1.6). Quantizing everything except the vision tower separates the two causes.

- [ ] Config per model in `configs/exp/` with `base: ../main.yaml` (or `../main_qwen25vl7b.yaml`),
      `quantization.skip_modules: [visual]` and `paths.outputs_dir: outputs/exp_vision16_<model>`.
- [ ] Run **nf4 only** on all 2,984 questions, for both models. That's ~15 min/model on an A100;
      for timings comparable to the main run, use A100s.
- [ ] Check that `nf4.meta.json` → `linear_counts.vision` shows plain `Linear` (no `Linear4bit`),
      and note the footprint (main nf4: 5.8 / 5.4 GiB).
- [ ] Compare 16bit / nf4 / nf4-vision16 per capability, with paired CIs. One way: put the main
      run's `16bit.jsonl` + meta into the experiment folder and run
      `scripts/analyze_rq1.py --configs <exp config> --out outputs/exp_vision16_rq1`.
- [ ] **Deliverable:** per-capability Δ with and without the vision tower quantized, and one
      sentence of interpretation. If a loss disappears with the vision tower at 16bit, it comes from vision.

## E3. Batched throughput

Every timing so far is at batch size 1. At larger batches, bitsandbytes' dequantization costs
can matter less (or more), so the cost picture may change.

- [ ] New script `scripts/exp/bench_batch.py`. Same processor settings (`processor_kwargs`),
      prompt, greedy decoding and `max_new_tokens=16` as `run_inference.py`, with left-padding for batches.
- [ ] Use 256 questions (e.g. the first 256 of the test fold). For each of 16bit / int8 / nf4 ×
      batch size 1 / 4 / 8 / 16: questions/second, peak memory, and a warmup before timing.
- [ ] Check that batching doesn't change answers: report the share of answers identical to batch 1
      (padding can change them).
- [ ] On an A100 and an L4. Est. ~1–2 GPU-hours.
- [ ] **Deliverable:** throughput vs batch size per precision and GPU (table + plot), and the
      largest batch that fits for each.
