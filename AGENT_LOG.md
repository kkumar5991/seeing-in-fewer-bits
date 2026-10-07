# Agent Track Log

Record of coding-agent work on this project: what was asked, what the agent assumed, what failed,
what humans corrected, and how results were verified. Add an entry per session.

Template:

```
## YYYY-MM-DD — <short title>
Agent / model:
Requested by:
Task:
Assumptions:
Failures / surprises:
Human corrections:
Verification:
Open items:
```

---

## 2026-10-07: Repository setup and Week 1 pilot scaffold

**Agent / model:** Claude Code (Claude Opus 5.5)
**Requested by:** Kishlay Kumar
**Task:** Create the GitHub repo, move the proposal into a git-ignored `Report/` folder, and scaffold the Week 1 pilot (model loading at three precisions, data sampling, scoring, summary).

**Assumptions (to be reviewed by the team):**
- Repo is **private** on GitHub (course project).
- Data comes from the lmms-lab Hugging Face mirrors (images embedded, no manual downloads). GQA uses `testdev_balanced` (12,578 questions on only 398 images). That is fine for the pilot, but image-grouped splits in Week 2 may need `val_balanced` for more image diversity.
- Prompt suffix is "Answer the question using a single word or phrase." (the standard short-answer VQA prompt), with greedy decoding and `max_new_tokens=16`.
- Visual token budget is `min_pixels=256*28*28` and `max_pixels=1024*28*28`. Lower resolution may depress TextVQA. This is a tunable trade-off against GPU memory.
- Reference precision is BF16 on Ampere+ GPUs and FP16 otherwise. The actual dtype is recorded in each run's metadata.
- Scoring normalizes predictions and ground truth with the official vqaEval.py rules every time (the EvalAI server behavior), not only when annotators disagree as the original script does. GQA uses exact match after the same normalization. Both choices are documented in `src/fewerbits/scoring.py`.
- Capability labels in `data.py` are **provisional**:
  - TextVQA → `text_reading`
  - VQAv2 → `counting` / `yes_no` / `other`, based on answer type and "how many"
  - GQA → its `semantic` type (rel/attr/obj/cat/global)

  For example, a GQA "attr" question about a person's race is labeled `attribute`. This needs a manual audit in Week 2.
- Each precision runs in its own process so peak-memory numbers are clean. Everything is pinned to one GPU with no CPU offload.
- When `skip_modules` is set, `lm_head` is added back so the transformers default (lm_head kept in 16-bit) still holds.
- VQAv2 val and TextVQA val may overlap with Qwen2.5-VL's training data. This matters little because we compare precisions against each other, but the report should mention it.

**Failures / surprises:**
- `lmms-lab/*` dataset paths now redirect to `lmms-lab-encoder/*`. The config uses the new names.
- The streaming shuffle buffer gives only local randomness within shards. That is acceptable for the pilot. The Week 2 stratified sampler should sample from full metadata instead.

**Human corrections:** none yet.

**Verification:**
- `pytest`: 12 scoring tests pass, covering normalization edge cases, consensus accuracy arithmetic, and GQA exact match.
- `build_pilot_set.py` ran end to end on 3 questions per dataset against the live HF datasets. The manifest schema and saved images were checked.
- `summarize.py` ran on synthetic outputs and produced all tables and paired deltas.
- **Not yet verified:** `run_inference.py` and `model.py` need a CUDA GPU and have not been run. The first GPU run should use `--limit 5` for each precision.

**Open items:**
- Run the pilot on a GPU and record memory, latency, and module-audit results here.
- Decide whether 3B fits, or switch to a smaller VLM for the whole study.
- Audit the capability labels and design the Week 2 stratified sampler.
