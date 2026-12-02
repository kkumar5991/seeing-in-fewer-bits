"""RQ1: which capabilities does quantization hurt, and by how much? One or more models.

For each config (model) and each low precision vs 16bit, on all folds (RQ1 trains nothing):
  deltas.csv       accuracy at each precision and Delta = acc_16bit - acc_low (positive = hurt) per
                   model / dataset / capability, with a 95% CI and a p-value from a bootstrap over
                   images, and Holm-adjusted p-values across the capability rows of each model
  transitions.csv  what happened to each answer: same answer, changed with the same score,
                   changed and worse, changed and better
  confidence.csv   how often the answer changes or gets worse, by the 16bit first-token margin
  resources.csv    accuracy, latency, footprint and peak memory per model x precision
  delta_by_capability.png/.pdf   Delta with 95% CI per capability, one panel per model
  rq1.md           all of the above as tables

Usage:
  python scripts/analyze_rq1.py                                     # main set, both models
  python scripts/analyze_rq1.py --configs configs/pilot.yaml configs/pilot_qwen3vl8b.yaml \
      --out outputs/rq1_pilot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fewerbits.config import load_config
from fewerbits.results import (REFERENCE, TRANSITIONS, holm, load_scored, mean_ci, paired,
                               resources, transition)

DATASET_ORDER = ["gqa", "vqav2", "textvqa"]
DATASET_LABEL = {"gqa": "GQA", "vqav2": "VQAv2", "textvqa": "TextVQA"}
CAPABILITY_ORDER = ["spatial_relational", "attribute", "existence", "category", "scene",
                    "yes_no", "counting", "other", "text_reading"]
CAPABILITY_LABEL = {"spatial_relational": "spatial / relational", "yes_no": "yes / no",
                    "text_reading": "text reading"}
# Confidence bins on the 16bit first-token margin (p_top1 - p_top2).
MARGIN_BINS = [0.0, 0.3, 0.7, 0.95, 1.0001]
MARGIN_LABELS = ["<0.3", "0.3-0.7", "0.7-0.95", ">=0.95"]
# Categorical slots 1 and 2 (blue, orange) of the reference palette; marker shape is the
# secondary encoding, so the two precisions are never told apart by color alone.
STYLE = {"int8": {"color": "#257de0", "marker": "o"}, "nf4": {"color": "#f47230", "marker": "s"}}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


def model_label(cfg: dict) -> str:
    return cfg["model"]["id"].split("/")[-1].removesuffix("-Instruct")


def _order(df: pd.DataFrame) -> pd.DataFrame:
    ds = {d: i for i, d in enumerate(["all"] + DATASET_ORDER)}
    cap = {c: i for i, c in enumerate(["all"] + CAPABILITY_ORDER)}
    key = df.dataset.map(ds).fillna(99) * 100 + df.capability.map(cap).fillna(99)
    return df.assign(_k=key).sort_values(["model", "low_precision", "_k"], kind="stable").drop(columns="_k")


def _groups(p: pd.DataFrame):
    """(dataset, capability, rows) at three levels: all questions, per dataset, per capability."""
    yield "all", "all", p
    for ds, g in p.groupby("dataset"):
        yield ds, "all", g
    for (ds, cap), g in p.groupby(["dataset", "capability"]):
        yield ds, cap, g


def deltas_table(pairs: dict, n_boot: int) -> pd.DataFrame:
    rows = []
    for (model, low), p in pairs.items():
        for ds, cap, g in _groups(p):
            ci = mean_ci(g.delta, g.dataset + ":" + g.image_id.astype(str), n_boot=n_boot)
            acc_ref = g.score_ref.mean()
            rows.append({
                "model": model, "low_precision": low, "dataset": ds, "capability": cap,
                "n": len(g), "n_images": g.groupby(["dataset", "image_id"]).ngroups,
                "acc_16bit": acc_ref, "acc_low": g.score_low.mean(),
                "delta": ci["mean"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                "rel_drop_pct": 100 * ci["mean"] / acc_ref if acc_ref else np.nan,
                "p_boot": ci["p_boot"],
                "degraded": int((g.delta > 0).sum()), "improved": int((g.delta < 0).sum()),
                "answer_changed_pct": 100 * g.answer_changed.mean(),
            })
    out = pd.DataFrame(rows)
    # Holm across the capability-level tests of each model (both low precisions together).
    out["p_holm"] = np.nan
    is_cap = out.capability != "all"
    for model, idx in out[is_cap].groupby("model").groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p_boot"])
    return _order(out)


def transitions_table(pairs: dict) -> pd.DataFrame:
    rows = []
    for (model, low), p in pairs.items():
        p = p.assign(transition=p.apply(transition, axis=1))
        for ds, cap, g in _groups(p):
            counts = g.transition.value_counts()
            rows.append({"model": model, "low_precision": low, "dataset": ds, "capability": cap,
                         "n": len(g), **{t: int(counts.get(t, 0)) for t in TRANSITIONS}})
    return _order(pd.DataFrame(rows))


def confidence_table(pairs: dict) -> pd.DataFrame:
    rows = []
    for (model, low), p in pairs.items():
        bins = pd.cut(p.first_token_margin, MARGIN_BINS, labels=MARGIN_LABELS, right=False)
        for label, g in p.groupby(bins, observed=False):
            rows.append({"model": model, "low_precision": low, "margin_16bit": label, "n": len(g),
                         "share_pct": 100 * len(g) / len(p),
                         "answer_changed_pct": 100 * g.answer_changed.mean() if len(g) else np.nan,
                         "degraded_pct": 100 * (g.delta > 0).mean() if len(g) else np.nan,
                         "improved_pct": 100 * (g.delta < 0).mean() if len(g) else np.nan})
    return pd.DataFrame(rows)


def resources_table(runs: dict) -> pd.DataFrame:
    frames = []
    for model, (df, metas) in runs.items():
        res = resources(df, metas).reset_index()
        res.insert(0, "model", model)
        if REFERENCE in set(res.precision):
            ref = res.set_index("precision").loc[REFERENCE]
            for col in ["peak_mem_GiB", "footprint_GiB"]:
                if col in res:
                    res[f"{col}_vs_16bit"] = res[col] / ref[col]
            res["latency_vs_16bit"] = res.latency_mean_s / ref.latency_mean_s
        frames.append(res)
    order = {"16bit": 0, "int8": 1, "nf4": 2}
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["model", "precision"], key=lambda s: s.map(order) if s.name == "precision" else s)


def plot_deltas(deltas: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = deltas[deltas.capability != "all"].copy()
    d = pd.concat([deltas[deltas.dataset == "all"], d])
    models = list(dict.fromkeys(d.model))
    lows = [p for p in ["int8", "nf4"] if p in set(d.low_precision)] or sorted(set(d.low_precision))
    keys = list(dict.fromkeys(zip(d.dataset, d.capability)))   # already in display order
    # Both models run the same set, so n is the same in every panel; if a run is incomplete the
    # label shows the smallest n.
    n_by_key = d.groupby(["dataset", "capability"]).n.min()

    def label(ds, cap):
        if ds == "all":
            return "All questions"
        return f"{DATASET_LABEL.get(ds, ds)}  {CAPABILITY_LABEL.get(cap, cap)}"

    y_of = {}
    y, prev_ds = 0.0, None
    for ds, cap in keys:
        if prev_ds is not None and ds != prev_ds:
            y += 0.6                       # gap between dataset groups
        y_of[(ds, cap)] = y
        y += 1.0
        prev_ds = ds

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                         "xtick.color": MUTED, "ytick.color": TEXT, "font.family": "sans-serif"})
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models) + 1.6, 0.32 * y + 1.4),
                             sharey=True, squeeze=False, layout="constrained")
    offsets = np.linspace(-0.18, 0.18, len(lows)) if len(lows) > 1 else [0.0]
    lo_all = min(d.ci_low.min(), 0) * 100
    hi_all = max(d.ci_high.max(), 0) * 100
    pad = 0.05 * (hi_all - lo_all or 1)
    for ax, model in zip(axes[0], models):
        ax.axvline(0, color=MUTED, lw=1, zorder=1)
        for off, low in zip(offsets, lows):
            g = d[(d.model == model) & (d.low_precision == low)]
            ys = np.array([y_of[(a, b)] + off for a, b in zip(g.dataset, g.capability)])
            st = STYLE.get(low, {"color": MUTED, "marker": "D"})
            ax.hlines(ys, g.ci_low * 100, g.ci_high * 100, color=st["color"], lw=2, zorder=2)
            ax.scatter(g.delta * 100, ys, s=36, marker=st["marker"], color=st["color"],
                       edgecolor="white", linewidth=1.5, zorder=3, label=low)
        ax.set_title(model, color=TEXT, fontsize=10, loc="left")
        ax.set_xlim(lo_all - pad, hi_all + pad)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Accuracy drop vs 16-bit (points)\n← quantized better · quantized worse →",
                      color=MUTED)
    ax0 = axes[0][0]
    ax0.set_yticks([y_of[k] for k in keys])
    ax0.set_yticklabels([f"{label(*k)}  (n={n_by_key[k]})" for k in keys])
    ax0.invert_yaxis()
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, [f"{low} vs 16-bit" for low in labels], loc="outside upper right",
               ncol=len(lows), frameon=False, fontsize=9)
    fig.suptitle("Accuracy drop from quantization, by capability (95% CI, bootstrap over images)",
                 x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _md_deltas(deltas: pd.DataFrame) -> str:
    t = deltas.copy()
    pts = lambda x: f"{100 * x:+.1f}"   # noqa: E731
    t["delta [95% CI] (pts)"] = [f"{pts(m)} [{pts(lo)}, {pts(hi)}]"
                                  for m, lo, hi in zip(t.delta, t.ci_low, t.ci_high)]
    t["acc_16bit"] = (100 * t.acc_16bit).round(1)
    t["acc_low"] = (100 * t.acc_low).round(1)
    t["rel_drop_pct"] = t.rel_drop_pct.round(1)
    t["answer_changed_pct"] = t.answer_changed_pct.round(1)
    t["p_boot"] = t.p_boot.round(3)
    t["p_holm"] = t.p_holm.round(3)
    cols = ["model", "low_precision", "dataset", "capability", "n", "acc_16bit", "acc_low",
            "delta [95% CI] (pts)", "rel_drop_pct", "degraded", "improved", "answer_changed_pct",
            "p_boot", "p_holm"]
    return t[cols].to_markdown(index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--configs", nargs="+",
                        default=["configs/main.yaml", "configs/main_qwen25vl7b.yaml"])
    parser.add_argument("--out", default="outputs/rq1")
    parser.add_argument("--n-boot", type=int, default=5000)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs, pairs = {}, {}
    for config in args.configs:
        cfg = load_config(config)
        model = model_label(cfg)
        df, metas = load_scored(cfg)
        runs[model] = (df, metas)
        if REFERENCE not in set(df.precision):
            print(f"{config}: no {REFERENCE} run, skipping its deltas")
            continue
        for low in sorted(set(df.precision) - {REFERENCE}):
            p = paired(df, low)
            n_ref = (df.precision == REFERENCE).sum()
            if len(p) < n_ref:
                print(f"{model} {low}: {len(p)}/{n_ref} questions paired (run incomplete?)")
            pairs[(model, low)] = p
    if not pairs:
        raise SystemExit("nothing to compare")

    deltas = deltas_table(pairs, args.n_boot)
    trans = transitions_table(pairs)
    conf = confidence_table(pairs)
    res = resources_table(runs)
    deltas.to_csv(out / "deltas.csv", index=False)
    trans.to_csv(out / "transitions.csv", index=False)
    conf.to_csv(out / "confidence.csv", index=False)
    res.to_csv(out / "resources.csv", index=False)
    plot_deltas(deltas, out / "delta_by_capability")

    headline = deltas[deltas.dataset == "all"]
    first = next(iter(pairs.values()))
    mix = ", ".join(f"{DATASET_LABEL.get(d, d)} {100 * s:.0f}%"
                    for d, s in first.dataset.value_counts(normalize=True).items())
    lines = ["# RQ1: capability-level effect of quantization", "",
             f"Configs: {', '.join(f'`{c}`' for c in args.configs)}. All folds.", "",
             "Delta = accuracy at 16bit minus accuracy at the low precision, in points: positive means "
             "quantization hurt. 95% CIs and p-values come from a paired bootstrap over images "
             f"({args.n_boot} resamples), so questions on the same image move together. `p_holm` "
             "is Holm-adjusted across the capability rows of each model (both low precisions). "
             f"`all` is weighted by the set's composition ({mix}), not a per-dataset average.", "",
             "## Headline", "", _md_deltas(headline), "",
             "![Delta by capability](delta_by_capability.png)", "",
             "## By dataset and capability", "", _md_deltas(deltas[deltas.dataset != "all"]), "",
             "## Answer transitions vs 16bit", "",
             "How many answers changed, and whether the change moved the score. Most changed answers "
             "can keep their score (for example a synonym that matches as many annotators).", "",
             trans.to_markdown(index=False), "",
             "## Sensitivity by 16bit confidence", "",
             "Questions binned by the 16bit first-token margin (top-1 minus top-2 probability).", "",
             conf.round(1).to_markdown(index=False), "",
             "## Resources", "",
             res.round(3).to_markdown(index=False), ""]
    (out / "rq1.md").write_text("\n".join(lines))
    print("\n".join(lines[:9]))
    print(f"Wrote {out}/rq1.md, deltas.csv, transitions.csv, confidence.csv, resources.csv, "
          "delta_by_capability.png/.pdf")


if __name__ == "__main__":
    main()
