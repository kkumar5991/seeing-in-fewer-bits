"""Analyze CV-Bench + MMVP results: 16bit vs nf4 (and variants) paired deltas by dataset and task.

Usage:
  python scripts/exp/analyze_cv_vision.py --config configs/exp/cv_vision_qwen3vl8b.yaml
  python scripts/exp/analyze_cv_vision.py --config configs/exp/cv_vision_qwen3vl8b.yaml \
      --variant nf4_vision16=outputs/exp_cv_vision16_qwen3vl8b/nf4.jsonl

Scoring (fixed 12/8): a prediction is reduced to an option letter, either written ("(b) No", "b",
"B.") or by matching its text to an option ("No"). Options come from the record's `choices`
(CV-Bench) or from the "(a) ... (b) ..." list in the question (MMVP). Letters A-F (CV-Bench count
questions have up to six options). The first version accepted A-D only and could not map MMVP text
answers, which marked 13 correct nf4 answers wrong and inflated MMVP's nf4 drop from 2 to 6 points.

MMVP is reported per question and per pair (both questions of a pair right, the benchmark's
standard metric). Pairs are questions (1, 2), (3, 4), ... by MMVP's own index. The build stored
the dataset row instead; rows come in file-name order ("1.jpg", "10.jpg", "100.jpg", ...), so the
index is recovered from the row (`mmvp_question_index`) unless the manifest has `q_idx`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from fewerbits.config import load_config
from fewerbits.data import read_manifest
from fewerbits.results import mean_ci
from fewerbits.scoring import clean_prediction, normalize_answer

LETTERS = "ABCDEF"
_LEAD_LETTER = re.compile(r"^\(?([A-Fa-f])\)?(?:[\s\.\:\)\-]|$)")
_STATED_LETTER = re.compile(r"\b(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-Fa-f])\)?\b", re.IGNORECASE)
_OPTION_LIST = re.compile(r"\(([a-fA-F])\)\s*(.*?)(?=\s*\([a-fA-F]\)|$)", re.DOTALL)
MMVP_SIZE = 300


def extract_choice_letter(text: str) -> str | None:
    s = clean_prediction(str(text)).strip()
    m = _LEAD_LETTER.match(s) or _STATED_LETTER.search(s)
    return m.group(1).upper() if m else None


def options_for(choices: list[str] | None, question: str = "") -> dict[str, str]:
    """Option letter -> option text, from `choices` or from a "(a) X (b) Y" list in the question."""
    if choices:
        return {LETTERS[i]: str(c) for i, c in enumerate(choices[: len(LETTERS)])}
    lines = question.splitlines()
    tail = lines[-1] if len(lines) > 1 else question
    return {m.group(1).upper(): m.group(2).strip() for m in _OPTION_LIST.finditer(tail)}


def predicted_letter(raw_pred: str, options: dict[str, str]) -> str | None:
    letter = extract_choice_letter(raw_pred)
    if letter:
        return letter
    pred = normalize_answer(clean_prediction(str(raw_pred)))
    exact = [k for k, v in options.items() if normalize_answer(v) == pred]
    if len(exact) == 1:
        return exact[0]
    inside = [k for k, v in options.items() if normalize_answer(v) and normalize_answer(v) in pred]
    return inside[0] if len(inside) == 1 else None


def score_mcq(raw_pred: str, answers: list[str], choices: list[str] | None = None, question: str = "") -> float:
    options = options_for(choices, question)
    pred_letter = predicted_letter(raw_pred, options)
    pred_norm = normalize_answer(clean_prediction(str(raw_pred)))
    for gt in answers:
        gt_letter = extract_choice_letter(str(gt))
        if gt_letter and pred_letter:
            if gt_letter == pred_letter:
                return 1.0
            continue
        if pred_norm == normalize_answer(str(gt)):
            return 1.0
    return 0.0


def mmvp_question_index(record: dict) -> int:
    """MMVP's 1-based question index: from the manifest if stored, else from the dataset row."""
    if "q_idx" in record:
        return int(record["q_idx"])
    row = int(record["uid"].split(":")[1])
    return int(sorted(str(k) for k in range(1, MMVP_SIZE + 1))[row])


def load_run(path: Path, manifest: dict) -> pd.DataFrame:
    df = pd.read_json(path, lines=True, dtype={"raw_prediction": str}).drop_duplicates("uid", keep="last")
    df = df[df.uid.isin(manifest.keys())].copy()
    df["raw_prediction"] = df["raw_prediction"].fillna("")
    recs = [manifest[u] for u in df.uid]
    opts = [options_for(r.get("choices"), r.get("question", "")) for r in recs]
    df["score"] = [score_mcq(p, r["answers"], r.get("choices"), r.get("question", ""))
                   for p, r in zip(df.raw_prediction, recs)]
    df["letter"] = [predicted_letter(p, o) or normalize_answer(clean_prediction(p))
                    for p, o in zip(df.raw_prediction, opts)]
    df["capability"] = [r["capability"] for r in recs]
    df["cluster"] = [f"mmvp_pair_{(mmvp_question_index(r) - 1) // 2}" if r["dataset"] == "mmvp"
                     else f"{r['dataset']}:{r['image_id']}" for r in recs]
    return df.set_index("uid")


def compute_cv_deltas(out_dir: Path, data_dir: Path, n_boot: int = 5000,
                      variants: dict[str, Path] | None = None) -> pd.DataFrame:
    """Rows per (low precision, dataset, task): accuracies, Delta = s_16bit - s_low with a 95% CI
    from a bootstrap over images (MMVP: over pairs), and real answer changes (option letters)."""
    manifest = {r["uid"]: r for r in read_manifest(data_dir / "manifest.jsonl")}
    ref_path = out_dir / "16bit.jsonl"
    lows = {"nf4": out_dir / "nf4.jsonl", **(variants or {})}
    lows = {k: v for k, v in lows.items() if Path(v).exists()}
    if not ref_path.exists() or not lows:
        raise SystemExit("Need 16bit.jsonl and at least one low-precision run to compare")
    ref = load_run(ref_path, manifest)

    rows = []
    for low_name, low_path in lows.items():
        low = load_run(Path(low_path), manifest)
        p = ref.join(low[["score", "letter"]].add_suffix("_low"), how="inner")
        p["delta"] = p.score - p.score_low
        p["answer_changed"] = p.letter != p.letter_low
        groups = [("all", "all", p)]
        for ds, g in p.groupby("dataset"):
            groups.append((ds, "all", g))
            groups += [(ds, cap, cg) for cap, cg in g.groupby("capability")]
        mm = p[p.dataset == "mmvp"]
        if len(mm):
            pairs = mm.groupby("cluster")[["score", "score_low"]].min()
            pairs = pairs.assign(delta=pairs.score - pairs.score_low, answer_changed=False, cluster=pairs.index)
            groups.append(("mmvp", "pairs (both right)", pairs))
        for ds, cap, g in groups:
            ci = mean_ci(g["delta"], g["cluster"], n_boot=n_boot)
            rows.append({
                "low": low_name, "dataset": ds, "task": cap, "n": len(g),
                "acc_16bit_pct": 100.0 * float(g["score"].mean()),
                "acc_low_pct": 100.0 * float(g["score_low"].mean()),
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
    parser.add_argument("--variant", action="append", default=[], metavar="NAME=JSONL",
                        help="another low-precision run on the same questions, e.g. nf4_vision16=...")
    parser.add_argument("--n-boot", type=int, default=5000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["paths"]["outputs_dir"])
    data_dir = Path(cfg["paths"]["data_dir"])
    variants = dict(v.split("=", 1) for v in args.variant)

    df = compute_cv_deltas(out_dir, data_dir, n_boot=args.n_boot,
                           variants={k: Path(v) for k, v in variants.items()})
    df.to_csv(out_dir / "deltas.csv", index=False)

    gpu = "unknown"
    m16 = out_dir / "16bit.meta.json"
    if m16.exists():
        gpu = json.loads(m16.read_text()).get("environment", {}).get("gpu", "unknown")

    lines = [
        f"# Computer Vision Benchmarks (CV-Bench + MMVP) — {cfg['model']['id']}",
        "",
        f"GPU: `{gpu}`. Delta = acc_16bit - acc_low (positive = quantization hurt). 95% CIs: bootstrap "
        "over images (MMVP: over question pairs). `answer_changed_pct` compares option letters.",
        "",
        df.round(2).to_markdown(index=False),
        "",
    ]
    (out_dir / "cv_vision.md").write_text("\n".join(lines))
    print(f"Wrote {out_dir}/cv_vision.md and deltas.csv")


if __name__ == "__main__":
    main()
