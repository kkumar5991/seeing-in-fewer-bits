"""Analyze E3 batched throughput outputs across GPUs (A100, L4), precisions, and batch sizes.

Outputs (default outputs/exp_batch_summary/):
  e3_throughput.csv
  e3_max_batch.csv
  e3_throughput_vs_batch.png/.pdf
  e3.md

Usage:
  python scripts/exp/analyze_e3.py --inputs outputs/exp_batch_a100 outputs/exp_batch_l4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def collect_runs(input_dirs: list[Path]) -> pd.DataFrame:
    rows = []
    for d in input_dirs:
        if not d.exists():
            continue
        for mpath in sorted(d.glob("*_bs*.meta.json")):
            meta = json.loads(mpath.read_text())
            env = meta.get("environment", {})
            rows.append({
                "source_dir": d.name,
                "gpu": env.get("gpu", "unknown"),
                "precision": meta.get("precision"),
                "batch_size": int(meta.get("batch_size")),
                "status": meta.get("status", "ok"),
                "n_questions": meta.get("n_questions"),
                "q_per_s": meta.get("q_per_s"),
                "latency_s_per_q": meta.get("latency_s_per_q"),
                "peak_mem_GiB": meta.get("peak_mem_GiB"),
                "accuracy_pct": meta.get("accuracy_pct"),
                "identical_raw_pct_vs_bs1": meta.get("identical_raw_pct_vs_bs1"),
                "identical_norm_pct_vs_bs1": meta.get("identical_norm_pct_vs_bs1"),
            })
    if not rows:
        return pd.DataFrame()
    prec_order = {"16bit": 0, "int8": 1, "nf4": 2}
    df = pd.DataFrame(rows)
    return df.sort_values(
        ["gpu", "precision", "batch_size"],
        key=lambda s: s.map(prec_order) if s.name == "precision" else s,
    ).reset_index(drop=True)


def max_batch_table(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["status"] == "ok"]
    if ok.empty:
        return pd.DataFrame()
    rows = []
    for (gpu, prec), g in ok.groupby(["gpu", "precision"], sort=False):
        best_bs = int(g["batch_size"].max())
        best_row = g.loc[g["batch_size"].idxmax()]
        peak_row = g.loc[g["q_per_s"].idxmax()]
        rows.append({
            "gpu": gpu,
            "precision": prec,
            "largest_batch_fit": best_bs,
            "q_per_s_at_largest": best_row["q_per_s"],
            "peak_mem_GiB_at_largest": best_row["peak_mem_GiB"],
            "best_q_per_s": peak_row["q_per_s"],
            "best_batch_size": int(peak_row["batch_size"]),
        })
    return pd.DataFrame(rows)


def plot_throughput(df: pd.DataFrame, out_stem: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = df[df["status"] == "ok"]
    if ok.empty:
        return
    gpus = list(dict.fromkeys(ok["gpu"]))
    styles = {
        "16bit": {"color": "#1f1f1f", "marker": "o"},
        "int8": {"color": "#257de0", "marker": "s"},
        "nf4": {"color": "#f47230", "marker": "^"},
    }
    fig, axes = plt.subplots(1, len(gpus), figsize=(4.8 * len(gpus), 4.0),
                             sharey=False, squeeze=False, layout="constrained")
    for ax, gpu in zip(axes[0], gpus):
        sub = ok[ok["gpu"] == gpu]
        for prec in ("16bit", "int8", "nf4"):
            g = sub[sub["precision"] == prec].sort_values("batch_size")
            if g.empty:
                continue
            st = styles[prec]
            ax.plot(g["batch_size"], g["q_per_s"], marker=st["marker"], color=st["color"],
                    lw=2, label=prec)
        ax.set_title(gpu, fontsize=10, loc="left")
        ax.set_xlabel("Batch size (left-padded)")
        ax.set_ylabel("Throughput (questions / s)")
        ax.set_xticks(sorted(sub["batch_size"].unique()))
        ax.grid(True, color="#e4e4e4", lw=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("E3: Batched Throughput vs Batch Size by Precision and GPU (Qwen3-VL-8B, n=256)",
                 x=0.01, ha="left", fontsize=10)
    fig.savefig(out_stem.with_suffix(".png"), dpi=200)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inputs", nargs="+", default=["outputs/exp_batch_a100", "outputs/exp_batch_l4"])
    parser.add_argument("--out", default="outputs/exp_batch_summary")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = collect_runs([Path(p) for p in args.inputs])
    if df.empty:
        raise SystemExit(f"No E3 batch outputs found in {args.inputs}")

    max_df = max_batch_table(df)
    df.to_csv(out / "e3_throughput.csv", index=False)
    max_df.to_csv(out / "e3_max_batch.csv", index=False)
    plot_throughput(df, out / "e3_throughput_vs_batch")

    lines = [
        "# E3: Batched Throughput by Precision and GPU",
        "",
        "## Throughput, Memory, and Agreement vs Batch-1",
        "",
        df.round(3).to_markdown(index=False),
        "",
        "## Largest Batch Size That Fits",
        "",
        max_df.round(3).to_markdown(index=False),
        "",
        "![Throughput vs batch size](e3_throughput_vs_batch.png)",
        "",
    ]
    (out / "e3.md").write_text("\n".join(lines))
    print(f"Wrote {out}/e3.md, e3_throughput.csv, e3_max_batch.csv, e3_throughput_vs_batch.png/.pdf")


if __name__ == "__main__":
    main()
