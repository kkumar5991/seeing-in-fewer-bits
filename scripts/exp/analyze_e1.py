"""Analyze E1 outputs: compare L4 setups (a/b/c) vs A100 reference and compute cascade accuracy/latency.

Outputs (in paths.outputs_dir, default outputs/exp_e1/):
  e1_runs.csv                  latency, peak memory, load time, identical-answer % vs A100
  e1_cascade.csv               accuracy vs seconds/question for always-nf4, always-16bit, 10/20/30%
  e1_accuracy_vs_latency.png/.pdf
  e1.md                        markdown summary with GPU names

Usage:
  python scripts/exp/analyze_e1.py --config configs/exp/e1_l4.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fewerbits.config import load_config
from fewerbits.routing import expected_top_sum
from fewerbits.scoring import clean_prediction, normalize_answer

GiB = 1024**3
SETUP_LABELS = {
    "a": "(a) L4 as-is (1x L4 24GB)",
    "b": "(b) L4 capped 14GiB + CPU offload",
    "c": "(c) 2x L4 dual-resident cascade",
}


def load_jsonl_df(path: Path) -> pd.DataFrame:
    df = pd.read_json(path, lines=True, dtype={"raw_prediction": str})
    df = df.drop_duplicates("uid", keep="last").copy()
    df["raw_prediction"] = df["raw_prediction"].fillna("")
    df["norm_prediction"] = [normalize_answer(clean_prediction(p)) for p in df["raw_prediction"]]
    return df


def agreement_vs_reference(run_df: pd.DataFrame, ref_df: pd.DataFrame) -> tuple[float, float, int]:
    merged = run_df[["uid", "raw_prediction", "norm_prediction"]].merge(
        ref_df[["uid", "raw_prediction", "norm_prediction"]],
        on="uid",
        suffixes=("_run", "_ref"),
    )
    if merged.empty:
        return np.nan, np.nan, 0
    raw_pct = 100.0 * float((merged["raw_prediction_run"] == merged["raw_prediction_ref"]).mean())
    norm_pct = 100.0 * float((merged["norm_prediction_run"] == merged["norm_prediction_ref"]).mean())
    return raw_pct, norm_pct, len(merged)


def compute_runs_table(out_dir: Path, ref_dir: Path) -> tuple[pd.DataFrame, dict]:
    ref_dfs = {}
    for prec in ("nf4", "16bit"):
        p = ref_dir / f"{prec}.jsonl"
        if p.exists():
            ref_dfs[prec] = load_jsonl_df(p)

    rows = []
    loaded = {}
    for setup in ("a", "b", "c"):
        for prec in ("nf4", "16bit"):
            jpath = out_dir / f"{setup}_{prec}.jsonl"
            mpath = out_dir / f"{setup}_{prec}.meta.json"
            if not jpath.exists():
                continue
            df = load_jsonl_df(jpath)
            meta = json.loads(mpath.read_text()) if mpath.exists() else {}
            loaded[(setup, prec)] = (df, meta)
            raw_pct, norm_pct, n_cmp = (
                agreement_vs_reference(df, ref_dfs[prec])
                if prec in ref_dfs else (np.nan, np.nan, 0)
            )
            env = meta.get("environment", {})
            mod = meta.get("model", {})
            peak_b = meta.get("inference_peak_mem_bytes")
            load_b = mod.get("load_peak_mem_bytes")
            foot_b = mod.get("footprint_bytes")
            rows.append({
                "setup": setup,
                "setup_label": SETUP_LABELS[setup],
                "precision": prec,
                "gpu": env.get("gpu", "unknown"),
                "n": len(df),
                "accuracy_pct": 100.0 * float(df["score"].mean()),
                "latency_mean_s": float(df["latency_s"].mean()),
                "latency_p50_s": float(df["latency_s"].median()),
                "latency_p95_s": float(df["latency_s"].quantile(0.95)),
                "load_time_s": mod.get("load_time_s"),
                "load_peak_mem_GiB": load_b / GiB if load_b else np.nan,
                "inference_peak_mem_GiB": peak_b / GiB if peak_b else np.nan,
                "footprint_GiB": foot_b / GiB if foot_b else np.nan,
                "n_compared_a100": n_cmp,
                "identical_raw_pct_a100": raw_pct,
                "identical_norm_pct_a100": norm_pct,
            })
    return pd.DataFrame(rows), loaded


def cascade_latency_s(nf4_lat: np.ndarray, bit16_lat: np.ndarray, router_scores: np.ndarray,
                      budget: float) -> float:
    """mean nf4 latency + (16bit latency of routed top-budget questions) / n."""
    n = len(nf4_lat)
    if n == 0:
        return np.nan
    routed_16bit_sum = expected_top_sum(router_scores, bit16_lat, budget * n)
    return float(np.mean(nf4_lat) + routed_16bit_sum / n)


def _curve_acc(curve_df: pd.DataFrame, col: str, budget: float) -> float:
    idx = (curve_df["budget"] - budget).abs().idxmin()
    return 100.0 * float(curve_df.loc[idx, col])


def compute_cascade_table(loaded: dict, preds_df: pd.DataFrame, curve_df: pd.DataFrame,
                          budgets: list[float]) -> pd.DataFrame:
    rows = []
    for setup in ("a", "b", "c"):
        if (setup, "nf4") not in loaded or (setup, "16bit") not in loaded:
            continue
        nf4_df, nf4_meta = loaded[(setup, "nf4")]
        b16_df, b16_meta = loaded[(setup, "16bit")]

        merged = (
            preds_df[["uid", "score_learned", "score_nf4_confidence", "score_low", "score_ref"]]
            .merge(nf4_df[["uid", "latency_s"]].rename(columns={"latency_s": "lat_nf4"}), on="uid")
            .merge(b16_df[["uid", "latency_s"]].rename(columns={"latency_s": "lat_16bit"}), on="uid")
        )
        if merged.empty:
            continue

        nf4_gpu = nf4_meta.get("environment", {}).get("gpu", "unknown")
        b16_gpu = b16_meta.get("environment", {}).get("gpu", "unknown")
        gpu_desc = nf4_gpu if setup != "c" else f"2x {nf4_gpu}"

        nf4_mean = float(merged["lat_nf4"].mean())
        b16_mean = float(merged["lat_16bit"].mean())
        acc_nf4 = _curve_acc(curve_df, "learned", 0.0)
        acc_16bit = _curve_acc(curve_df, "learned", 1.0)

        rows.append({
            "setup": setup,
            "setup_label": SETUP_LABELS[setup],
            "gpu": gpu_desc,
            "policy": "always_nf4",
            "budget_pct": 0.0,
            "accuracy_pct": acc_nf4,
            "latency_s_per_q": nf4_mean,
            "speedup_vs_always_16bit": b16_mean / nf4_mean if nf4_mean else np.nan,
        })
        for policy, score_col, curve_col in [
            ("score_learned", "score_learned", "learned"),
            ("score_nf4_confidence", "score_nf4_confidence", "nf4 confidence"),
        ]:
            for b in budgets:
                lat = cascade_latency_s(
                    merged["lat_nf4"].to_numpy(),
                    merged["lat_16bit"].to_numpy(),
                    merged[score_col].to_numpy(),
                    b,
                )
                rows.append({
                    "setup": setup,
                    "setup_label": SETUP_LABELS[setup],
                    "gpu": gpu_desc,
                    "policy": policy,
                    "budget_pct": 100.0 * b,
                    "accuracy_pct": _curve_acc(curve_df, curve_col, b),
                    "latency_s_per_q": lat,
                    "speedup_vs_always_16bit": b16_mean / lat if lat else np.nan,
                })
        rows.append({
            "setup": setup,
            "setup_label": SETUP_LABELS[setup],
            "gpu": gpu_desc,
            "policy": "always_16bit",
            "budget_pct": 100.0,
            "accuracy_pct": acc_16bit,
            "latency_s_per_q": b16_mean,
            "speedup_vs_always_16bit": 1.0,
        })
    return pd.DataFrame(rows)


def plot_cascade(cascade_df: pd.DataFrame, out_stem: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    setups = [s for s in ("a", "b", "c") if s in set(cascade_df["setup"])]
    if not setups:
        return
    fig, axes = plt.subplots(1, len(setups), figsize=(4.5 * len(setups), 4.0),
                             sharey=True, squeeze=False, layout="constrained")
    styles = {
        "score_learned": {"color": "#257de0", "marker": "o", "label": "Cascade (learned)"},
        "score_nf4_confidence": {"color": "#f47230", "marker": "s", "label": "Cascade (nf4 conf)"},
    }

    for ax, setup in zip(axes[0], setups):
        sub = cascade_df[cascade_df["setup"] == setup]
        nf4 = sub[sub["policy"] == "always_nf4"].iloc[0]
        b16 = sub[sub["policy"] == "always_16bit"].iloc[0]

        ax.scatter(nf4["latency_s_per_q"], nf4["accuracy_pct"], s=80, marker="D",
                   color="#00b894", zorder=4, label="Always nf4")
        ax.scatter(b16["latency_s_per_q"], b16["accuracy_pct"], s=80, marker="^",
                   color="#1f1f1f", zorder=4, label="Always 16bit")

        for pol, st in styles.items():
            g = sub[sub["policy"] == pol].sort_values("budget_pct")
            xs = np.concatenate([[nf4["latency_s_per_q"]], g["latency_s_per_q"].to_numpy()])
            ys = np.concatenate([[nf4["accuracy_pct"]], g["accuracy_pct"].to_numpy()])
            ax.plot(xs, ys, color=st["color"], lw=1.8, alpha=0.8, zorder=2)
            ax.scatter(g["latency_s_per_q"], g["accuracy_pct"], color=st["color"],
                       marker=st["marker"], s=50, zorder=3, label=st["label"])
            for _, r in g.iterrows():
                ax.annotate(f"{int(r['budget_pct'])}%",
                            (r["latency_s_per_q"], r["accuracy_pct"]),
                            textcoords="offset points", xytext=(4, 4), fontsize=7.5)

        ax.set_title(f"{SETUP_LABELS[setup]}\n[{nf4['gpu']}]", fontsize=9.5, loc="left")
        ax.set_xlabel("Latency (seconds / question)")
        ax.grid(True, color="#e4e4e4", lw=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0][0].set_ylabel("Test accuracy (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("E1: Accuracy vs Latency on L4 Setups (Qwen3-VL-8B, test fold n=598)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.savefig(out_stem.with_suffix(".png"), dpi=200)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/exp/e1_l4.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["paths"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = Path(cfg["e1"]["reference_dir"])
    router_dir = Path(cfg["e1"]["router_dir"])

    runs_df, loaded = compute_runs_table(out_dir, ref_dir)
    if runs_df.empty:
        raise SystemExit(f"No E1 runs found in {out_dir}")
    runs_df.to_csv(out_dir / "e1_runs.csv", index=False)

    preds_df = pd.read_csv(router_dir / "test_predictions.csv")
    curve_df = pd.read_csv(router_dir / "curve.csv")
    budgets = list(cfg["e1"].get("budgets", [0.1, 0.2, 0.3]))
    cascade_df = compute_cascade_table(loaded, preds_df, curve_df, budgets)
    cascade_df.to_csv(out_dir / "e1_cascade.csv", index=False)
    plot_cascade(cascade_df, out_dir / "e1_accuracy_vs_latency")

    lines = [
        "# E1: nf4 -> 16bit Cascade on Smaller GPUs (L4)",
        "",
        f"Config `{args.config}`, model `{cfg['model']['id']}`, test fold (`n=598`).",
        f"Router scores from `{router_dir}/test_predictions.csv`; accuracy from `{router_dir}/curve.csv`.",
        "",
        "## Per-setup runs (latency, memory, agreement vs A100)",
        "",
        runs_df.round(3).to_markdown(index=False),
        "",
        "## Cascade accuracy vs latency",
        "",
        cascade_df.round(3).to_markdown(index=False),
        "",
        "![Accuracy vs latency](e1_accuracy_vs_latency.png)",
        "",
    ]
    (out_dir / "e1.md").write_text("\n".join(lines))
    print(f"Wrote {out_dir}/e1.md, e1_runs.csv, e1_cascade.csv, e1_accuracy_vs_latency.png/.pdf")


if __name__ == "__main__":
    main()
