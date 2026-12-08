"""Analyze stress-test benchmarks (ChartQA + HallusionBench): 16bit vs nf4 paired deltas.

Usage:
  python scripts/exp/analyze_stress.py --config configs/exp/stress_qwen3vl8b.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from fewerbits.config import load_config  # noqa: E402
from fewerbits.data import read_manifest  # noqa: E402
from fewerbits.results import mean_ci, paired  # noqa: E402
from fewerbits.scoring import clean_prediction, normalize_answer  # noqa: E402


def _to_float(s: str) -> float | None:
    s = s.strip().replace(",", "")
    pct = s.endswith("%")
    if pct:
        s = s[:-1].strip()
    try:
        val = float(s)
        return val / 100.0 if pct else val
    except ValueError:
        return None


def score_chartqa(raw_pred: str, answers: list[str]) -> float:
    """ChartQA relaxed accuracy: exact normalized string or numeric within 5% tolerance."""
    pred_clean = clean_prediction(raw_pred)
    pred_norm = normalize_answer(pred_clean)
    p_num = _to_float(pred_clean)
    for gt in answers:
        gt_str = str(gt)
        if pred_norm == normalize_answer(gt_str):
            return 1.0
        g_num = _to_float(gt_str)
        if p_num is not None and g_num is not None:
            if g_num == 0.0 and p_num == 0.0:
                return 1.0
            if g_num != 0.0 and abs(p_num - g_num) / abs(g_num) <= 0.05:
                return 1.0
            p_raw = _to_float(pred_clean.rstrip("%"))
            g_raw = _to_float(gt_str.rstrip("%"))
            if p_raw is not None and g_raw is not None and g_raw != 0.0:
                if abs(p_raw - g_raw) / abs(g_raw) <= 0.05:
                    return 1.0
    return 0.0


def score_hallusion(raw_pred: str, answers: list[str]) -> float:
    pred = normalize_answer(clean_prediction(raw_pred))
    first = pred.split()[0] if pred else ""
    for gt in answers:
        gt_norm = normalize_answer(str(gt))
        if pred == gt_norm or first == gt_norm:
            return 1.0
    return 0.0


def score_stress(dataset: str, raw_pred: str, answers: list[str]) -> float:
    if dataset == "chartqa":
        return score_chartqa(raw_pred, answers)
    if dataset == "hallusion":
        return score_hallusion(raw_pred, answers)
    raise ValueError(f"unknown stress dataset {dataset!r}")


def compute_stress_deltas(out_dir: Path, data_dir: Path, n_boot: int = 5000) -> pd.DataFrame:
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
            score_stress(d, pred, manifest[u]["answers"])
            for d, pred, u in zip(df["dataset"], df["raw_prediction"], df["uid"])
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
            "capability": cap,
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
    parser.add_argument("--config", default="configs/exp/stress_qwen3vl8b.yaml")
    parser.add_argument("--n-boot", type=int, default=5000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["paths"]["outputs_dir"])
    data_dir = Path(cfg["paths"]["data_dir"])

    df = compute_stress_deltas(out_dir, data_dir, n_boot=args.n_boot)
    df.to_csv(out_dir / "deltas.csv", index=False)

    gpu = "unknown"
    m16 = out_dir / "16bit.meta.json"
    if m16.exists():
        gpu = json.loads(m16.read_text()).get("environment", {}).get("gpu", "unknown")

    lines = [
        f"# Stress Benchmarks (ChartQA + HallusionBench) — {cfg['model']['id']}",
        "",
        f"GPU: `{gpu}`. Delta = acc_16bit - acc_nf4 (positive = quantization hurt).",
        "",
        df.round(2).to_markdown(index=False),
        "",
    ]
    (out_dir / "stress.md").write_text("\n".join(lines))
    print(f"Wrote {out_dir}/stress.md and deltas.csv")


if __name__ == "__main__":
    main()
