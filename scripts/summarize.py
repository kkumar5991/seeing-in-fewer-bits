"""Compare precisions: per-dataset and per-capability scores, paired deltas, answer transitions, resources.

Scores are recomputed from raw predictions, so scoring fixes apply without re-running inference.

Usage: python scripts/summarize.py --config configs/pilot.yaml
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fewerbits.config import load_config
from fewerbits.data import read_manifest
from fewerbits.scoring import score

REFERENCE = "16bit"
GiB = 1024**3


def paired_bootstrap_ci(deltas: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(deltas, size=(n_boot, len(deltas)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_dir = Path(cfg["paths"]["data_dir"])
    out_dir = Path(cfg["paths"]["outputs_dir"])

    answers = {r["uid"]: r["answers"] for r in read_manifest(data_dir / "manifest.jsonl")}
    frames, metas = [], {}
    for path in sorted(out_dir.glob("*.jsonl")):
        precision = path.stem
        df = pd.read_json(path, lines=True)
        df["precision"] = precision
        df["score"] = [score(d, p, answers[u]) for d, p, u in zip(df.dataset, df.raw_prediction, df.uid)]
        frames.append(df)
        meta_path = out_dir / f"{precision}.meta.json"
        if meta_path.exists():
            metas[precision] = json.loads(meta_path.read_text())
    if not frames:
        raise SystemExit(f"no outputs in {out_dir}")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out_dir / "scored.csv", index=False)

    lines = [f"# Pilot summary: {cfg['model']['id']}", "", f"Config `{args.config}`, outputs `{out_dir}`.", ""]

    lines += ["## Score by dataset", "",
              df.pivot_table(index="dataset", columns="precision", values="score", aggfunc="mean")
              .round(4).to_markdown(), ""]
    lines += ["## Score by capability", "",
              df.pivot_table(index=["dataset", "capability"], columns="precision", values="score",
                             aggfunc="mean").round(4).to_markdown(), ""]
    lines += ["## Questions per capability", "",
              df[df.precision == df.precision.iloc[0]].groupby(["dataset", "capability"]).size()
              .rename("n").to_frame().to_markdown(), ""]

    wide = df.pivot_table(index=["uid", "dataset"], columns="precision", values="score").reset_index()
    if REFERENCE in wide:
        rows = []
        for low in [p for p in wide.columns[2:] if p != REFERENCE]:
            for ds, g in wide.dropna(subset=[REFERENCE, low]).groupby("dataset"):
                delta = (g[REFERENCE] - g[low]).to_numpy()  # Delta_i = s_H - s_L
                lo, hi = paired_bootstrap_ci(delta)
                rows.append({"low_precision": low, "dataset": ds, "n": len(delta),
                             "mean_delta": delta.mean(), "ci95_low": lo, "ci95_high": hi,
                             "degraded": int((delta > 0).sum()), "improved": int((delta < 0).sum()),
                             "unchanged": int((delta == 0).sum())})
        lines += [f"## Paired change vs {REFERENCE} (Delta = s_16bit - s_low; positive = quantization hurt)", "",
                  pd.DataFrame(rows).round(4).to_markdown(index=False), ""]

    res = df.groupby("precision").agg(
        latency_mean_s=("latency_s", "mean"),
        latency_p50_s=("latency_s", "median"),
        latency_p95_s=("latency_s", lambda s: s.quantile(0.95)),
        input_tokens_mean=("n_input_tokens", "mean"),
    )
    for p, m in metas.items():
        res.loc[p, "footprint_GiB"] = m["model"]["footprint_bytes"] / GiB
        if m.get("inference_peak_mem_bytes"):
            res.loc[p, "peak_mem_GiB"] = m["inference_peak_mem_bytes"] / GiB
        res.loc[p, "load_time_s"] = m["model"]["load_time_s"]
        res.loc[p, "gpu"] = m["environment"].get("gpu")
    lines += ["## Resources", "", res.round(3).to_markdown(), ""]

    for p, m in metas.items():
        lines += [f"## Linear layers by component ({p})", "",
                  "```", json.dumps(m["model"]["linear_counts"], indent=2), "```", ""]

    summary = "\n".join(lines)
    (out_dir / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
