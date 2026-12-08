#!/usr/bin/env bash
# From your checkout on the A100 VM: bash scripts/exp/run_mmvp_a100.sh
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
if [[ "${MMVP_KAGGLE:-0}" != 1 ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv

root="${MMVP_WORKDIR:-$HOME/mmvp-a100}"
mkdir -p "$root"
root="$(cd "$root" && pwd)"
if [[ "${MMVP_KAGGLE:-0}" != 1 ]]; then
  venv="${MMVP_VENV:-$root/venv}"
  if [[ ! -x "$venv/bin/python" ]]; then
    python3 -m venv --system-site-packages "$venv"
  fi
  source "$venv/bin/activate"
fi
python -m pip install -e . 'transformers==4.57.1' 'scikit-learn>=1.2'
python - <<'GPU'
import os
import torch

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot see CUDA.")
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print("Inference GPUs:", names)
if os.getenv("MMVP_KAGGLE") == "1":
    pair = len(names) == 2 and all("T4" in name for name in names)
    large = (torch.cuda.get_device_capability(0)[0] >= 8 and
             torch.cuda.get_device_properties(0).total_memory >= 21 * 1024**3)
    if not (large or pair):
        raise SystemExit("Select an A100, L4, or T4 x2.")
elif "A100" not in names[0]:
    raise SystemExit("Expected an A100.")
GPU

run="$(mktemp -d "$root/run-XXXXXXXX")"
git rev-parse HEAD > "$run/revision.txt"
echo "Results directory: $run"
python - "$run" <<'PY' | tee "$run/run.log"
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fewerbits.config import load_config
from fewerbits.data import MAIN_FILE_PATTERNS, read_manifest, write_manifest
from fewerbits.results import load_scored, paired
from fewerbits.routing import CONF_COLS, add_question_features, make_router
from fewerbits.sampling import assign_folds

run = Path(sys.argv[1])
main = load_config("configs/main.yaml")
study = Path("outputs/main_qwen3vl8b")
rq2 = Path("outputs/rq2_qwen3-vl-8b_nf4")
expected = {r["uid"] for r in read_manifest(study / "nf4.jsonl")}

def recover_metadata():
    """Read only annotation columns from the original HF parquet files."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    records = []
    for ds, cfg in main["data"]["datasets"].items():
        print("Recovering original main-set metadata:", ds)
        gqa = ds == "gqa"
        qid, image, answers = ("id", "imageId", "answer") if gqa else ("question_id", "image_id", "answers")
        cols = [qid, image, "question", answers] + (["types"] if gqa else [])
        pattern = MAIN_FILE_PATTERNS[ds].format(**cfg)
        for path in sorted(fs.glob(f"datasets/{cfg['hf_path']}/{pattern}")):
            with fs.open(path, "rb", block_size=1024 * 1024, cache_type="readahead") as source:
                for batch in pq.ParquetFile(source).iter_batches(columns=cols, batch_size=4096):
                    for row in batch.to_pylist():
                        uid = f"{ds}:{row[qid]}"
                        if uid not in expected:
                            continue
                        gold = row[answers]
                        if gqa:
                            gold = [gold]
                        elif ds == "vqav2":
                            gold = [a["answer"] for a in gold]
                        records.append(dict(uid=uid, dataset=ds, image_id=str(row[image]),
                                            question=row["question"], answers=gold,
                                            meta=row["types"] if gqa else {}))
    folds = assign_folds(records, main["data"]["folds"], main["data"]["seed"])
    for row in records:
        row["fold"] = folds[row["uid"]]
    return records

manifest = Path(os.environ.get("MAIN_MANIFEST", "data/main/manifest.jsonl"))
records = read_manifest(manifest) if manifest.is_file() else recover_metadata()
fingerprint = "\n".join(sorted(f"{r['uid']}\t{r['fold']}" for r in records))
if (len(records) != 2984 or {r["uid"] for r in records} != expected or
        hashlib.sha256(fingerprint.encode()).hexdigest() !=
        "e71e448e2533fd437862561ac81950089bc4f695256a2ac12096d88bb550483f"):
    raise ValueError("The main metadata does not reproduce the original question IDs and folds.")
write_manifest(records, run / "manifest.jsonl")
main["paths"]["data_dir"] = str(run)
scored, _ = load_scored(main)
labels = paired(scored, "nf4")[["uid", "delta"]]
low = scored.loc[scored.precision == "nf4",
                 ["uid", "dataset", "capability", "question", "n_input_tokens", "fold", *CONF_COLS]]
frame = add_question_features(labels.merge(low, on="uid", validate="one_to_one"))
train = frame.loc[frame.fold == "train"]
if len(train) != 1790 or int((train.delta > 0).sum()) != 68:
    raise ValueError("Training labels differ from the archived RQ2 report.")
router = make_router("conf+meta", "gbt", 0, {"lr": 0.1, "depth": 2})
router.fit(train, (train.delta > 0).astype(int))
original = pd.read_csv(rq2 / "test_predictions.csv").set_index("uid")
check = frame.loc[frame.fold == "test"].set_index("uid").loc[original.index]
prob = router.predict_proba(check)[:, 1]
print("Original RQ2 held-out check, max score difference:",
      float(np.max(np.abs(prob - original.score_learned))))

# Use the same MMVP builder, prompt, greedy decoding and MCQ scorer as manav.
sys.path.insert(0, str(Path("scripts/exp").resolve()))
from build_cv_vision_set import build_mmvp
base = Path("configs/exp/cv_vision_qwen3vl8b.yaml").resolve()
cfg = load_config(base)
data = run / "mmvp"
images = data / "images"
images.mkdir(parents=True)
rows = build_mmvp(cfg["cv_vision"]["mmvp"], images, cfg["cv_vision"]["seed"])
if len(rows) != 300 or len({r["uid"] for r in rows}) != 300 or not all(
        r["question"] and any(r["answers"]) for r in rows):
    raise ValueError("Expected all 300 MMVP questions and answers.")
write_manifest(rows, data / "manifest.jsonl")
cfg_path = run / "config.yaml"
pred = run / "predictions"
cfg_path.write_text(yaml.safe_dump({"base": str(base), "paths": {
    "data_dir": str(data), "outputs_dir": str(pred)}}))

def infer(precision):
    subprocess.run([sys.executable, "-u", "scripts/exp/run_cv_vision.py",
                    "--config", str(cfg_path), "--precision", precision], check=True)
    meta = json.loads((pred / f"{precision}.meta.json").read_text())
    if os.getenv("MMVP_KAGGLE") != "1" and "A100" not in meta["environment"]["gpu"]:
        raise ValueError(f"Wrong GPU for {precision}")
    answers = pd.DataFrame(read_manifest(pred / f"{precision}.jsonl")).set_index("uid")
    if len(answers) != 300 or set(answers.index) != {r["uid"] for r in rows}:
        raise ValueError(f"Incomplete {precision} run")
    return answers

nf4 = infer("nf4")
features = nf4.join(pd.DataFrame(rows).set_index("uid")[["question"]])
scores = router.predict_proba(add_question_features(features))[:, 1]
decisions = pd.DataFrame({"router_probability": scores}, index=nf4.index)
decisions = decisions.sort_values(["router_probability", "uid"], ascending=[False, True])
for pct in (10, 20, 30):
    decisions[f"route_{pct}"] = np.arange(len(decisions)) < len(decisions) * pct // 100
decisions.to_csv(run / ("decisions_before_reference.csv" if os.getenv("MMVP_KAGGLE") == "1" else "decisions_before_bf16.csv"))

# Serve the routed batch first. The rest of the BF16 pass measures the full comparator.
by_uid = {r["uid"]: r for r in rows}
write_manifest([by_uid[uid] for uid in decisions.index], data / "manifest.jsonl")
bf16 = infer("16bit")
reference_meta = json.loads((pred / "16bit.meta.json").read_text())
gpu = reference_meta["environment"]["gpu"]
dtype = reference_meta["model"]["compute_dtype"].split(".")[-1]
reference = {"bfloat16": "BF16", "float16": "FP16"}[dtype]
decisions["nf4_correct"] = nf4.score
decisions["bf16_correct"] = bf16.score
summary = []
for name, route in [("Always NF4", np.zeros(300, dtype=bool)),
                    *[(f"Router {p}%", decisions[f"route_{p}"].to_numpy()) for p in (10, 20, 30)],
                    (f"Always {reference}", np.ones(300, dtype=bool))]:
    correct = np.where(route, decisions.bf16_correct, decisions.nf4_correct)
    acc = 100 * correct.mean()
    summary.append(dict(policy=name, bf16_questions=int(route.sum()), correct=int(correct.sum()),
                        accuracy_pct=acc, pp_vs_nf4=acc-100*nf4.score.mean(),
                        pp_vs_bf16=acc-100*bf16.score.mean()))
summary = pd.DataFrame(summary)
if reference != "BF16":
    summary.rename(columns={"bf16_questions": "fp16_questions", "pp_vs_bf16": "pp_vs_fp16"}, inplace=True)
    decisions.rename(columns={"bf16_correct": "fp16_correct"}, inplace=True)
summary["gpu"] = gpu
summary["reference_dtype"] = dtype
decisions.to_csv(run / "per_question.csv")
summary.to_csv(run / "summary.csv", index=False)
print(f"\nFresh {gpu} results (300 questions; percentage-point differences):")
print(summary.round(2).to_string(index=False))
print("Saved:", run / "summary.csv")
PY
