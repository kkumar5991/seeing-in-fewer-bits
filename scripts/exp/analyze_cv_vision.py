"""Analyze CV-Bench + MMVP results: 16bit vs nf4 paired deltas by dataset and vision task.

Usage:
  python scripts/exp/analyze_cv_vision.py --config configs/exp/cv_vision_qwen3vl8b.yaml
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from fewerbits.config import load_config
from fewerbits.data import read_manifest
from fewerbits.results import mean_ci, paired
from fewerbits.scoring import clean_prediction, normalize_answer


def extract_choice_letter(text: str) -> str | None:
    s = clean_prediction(text).strip()
    m = re.match(r"^\(?([A-Da-d])\)?(?:[\s\.\:\)\-]|$)", s)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-Da-d])\)?\b", s, re.IGNORECASE)
    if m2:
        return m2.group(1).upper()
    return None


def score_mcq(raw_pred: str, answers: list[str], choices: list[str] | None = None) -> float:
    pred_letter = extract_choice_letter(raw_pred)
    pred_norm = normalize_answer(clean_prediction(raw_pred))
    for gt in answers:
        gt_letter = extract_choice_letter(str(gt))
        if gt_letter and pred_letter and gt_letter == pred_letter:
            return 1.0
        if pred_norm == normalize_answer(str(gt)):
            return 1.0
        if choices and gt_letter:
            idx = ord(gt_letter) - ord("A")
            if 0 <= idx < len(choices) and pred_norm == normalize_answer(str(choices[idx])):
                return 1.0
    return 0.0


def compute_cv_deltas(out_dir: Path, data_dir: Path, n_boot: int = 5000) -> pd.DataFrame:
    manifest = {r["uid"]: r for r in read_manifest(data_dir / "manifest.jsonl")}
    frames = []
    for prec in ("16bit", "nf4"):
        p = out_dir / f"{prec}.jsonl"
        if not p.exists():
            continue
        df = pd.read_json(p, lines=True, dtype={"raw_prediction": str}).drop_duplicates("uid", keep="last")
        df["precision"] = prec
        df["raw_prediction"] = df["raw_prediction"].fillna("")
        df["score"] = [
            score_mcq(pred, manifest[u]["answers"], manifest[u].get("choices"))
            for pred, u in zip(df["raw_prediction"], df["uid"])
        ]
        df["image_id"] = [manifest[u]["image_id"] for u in df["uid"]]
        df["capability"] = [manifest[u]["capability"] for u in df["uid"]]
        df["answer"] = [normalize_answer(clean_prediction(x)) for x in df["raw_prediction"]]
        frames.append(df)

    if len(frames) < 2:
        raise SystemExit("Need both 16bit.jsonl and nf4.jsonl to compare")

    all_df = pd.concat(frames, ignore_index=True)
    p = paired(all_df, "nf4", reference="16bit")

    groups = [("all", "all", p)]
    for ds, g in p.groupby("dataset"):
        groups.append((ds, "all", g))
        for cap, cg in g.groupby("capability"):
            groups.append((ds, cap, cg))

    rows = []
    for ds, cap, g in groups:
        ci = mean_ci(g["delta"], g["dataset"] + ":" + g["image_id"].astype(str), n_boot=n_boot)
        rows.append({
            "dataset": ds,
            "task": cap,
            "n": len(g),
            "acc_16bit_pct": 100.0 * float(g["score_ref"].mean()),
            "acc_nf4_pct": 100.0 * float(g["score_low"].mean()),
            "delta_pts": 100.0 * ci["mean"],
            "ci_low_pts": 100.0 * ci["ci_low"],
            "ci_high_pts": 100.0 * ci["ci_high"],
            "p_boot": ci["p_boot"],
            "degraded": int((g["delta"] > 0).sum()),
            "improved": int((g["delta"] < 0).sum()),
            "answer_changed_pct": 100.0 * float(g["answer_changed"].mean()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/exp/cv_vision_qwen3vl8b.yaml")
    parser.add_argument("--n-boot", type=int, default=5000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["paths"]["outputs_dir"])
    data_dir = Path(cfg["paths"]["data_dir"])

    df = compute_cv_deltas(out_dir, data_dir, n_boot=args.n_boot)
    df.to_csv(out_dir / "deltas.csv", index=False)

    gpu = "unknown"
    m16 = out_dir / "16bit.meta.json"
    if m16.exists():
        gpu = json.loads(m16.read_text()).get("environment", {}).get("gpu", "unknown")

    lines = [
        f"# Computer Vision Benchmarks (CV-Bench + MMVP) — {cfg['model']['id']}",
        "",
        f"GPU: `{gpu}`. Delta = acc_16bit - acc_nf4 (positive = quantization hurt).",
        "",
        df.round(2).to_markdown(index=False),
        "",
    ]
    (out_dir / "cv_vision.md").write_text("\n".join(lines))
    print(f"Wrote {out_dir}/cv_vision.md and deltas.csv")


if __name__ == "__main__":
    main()
