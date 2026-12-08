"""Which component's quantization causes the nf4 loss? Main set, both models.

Compares, per model and per dataset / capability, against 16bit:
  nf4                     everything 4-bit (main run)
  nf4, vision at 16bit    language model 4-bit, vision tower 16bit  (outputs/exp_vision16_<model>/nf4.jsonl)
  vision only 4-bit       vision tower 4-bit, language model 16bit  (outputs/exp_visiononly4_<model>/nf4.jsonl)
Variants whose files don't exist yet are skipped. Every comparison uses the questions all available
runs share (rebuilt sets can differ slightly; see extraexperiments.md), rescored from the manifest.

For each variant: Delta = acc_16bit - acc_variant with a 95% CI (bootstrap over images), and
recovered = acc_variant - acc_nf4 with its own paired CI and p-value, the direct test of whether
keeping a component at 16bit removes the loss.

Outputs (default outputs/components/): components.csv, components.md, components.png/.pdf
(all rows) and components_key.png/.pdf (headline rows, for slides).

Usage: python scripts/analyze_components.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fewerbits.config import load_config
from fewerbits.data import read_manifest
from fewerbits.results import load_scored, mean_ci
from fewerbits.scoring import score

CONFIGS = ["configs/main.yaml", "configs/main_qwen25vl7b.yaml"]
VARIANTS = {"nf4, vision at 16bit": "exp_vision16_{m}", "vision only 4-bit": "exp_visiononly4_{m}"}
SETTINGS = ["nf4", *VARIANTS]
# Categorical slots 2, 3, 5 of the reference palette; marker shape is the secondary encoding.
STYLE = {"nf4": ("#f47230", "s"), "nf4, vision at 16bit": ("#00b894", "D"), "vision only 4-bit": ("#ee7fac", "^")}
LEGEND = {"nf4": "all 4-bit (nf4)", "nf4, vision at 16bit": "language 4-bit, vision 16-bit",
          "vision only 4-bit": "vision 4-bit, language 16-bit"}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
DATASET_ORDER = ["all", "gqa", "vqav2", "textvqa"]
DATASET_LABEL = {"all": "All", "gqa": "GQA", "vqav2": "VQAv2", "textvqa": "TextVQA"}
CAP_ORDER = ["all", "spatial_relational", "attribute", "existence", "category", "scene",
             "yes_no", "counting", "other", "text_reading"]
KEY_ROWS = [("all", "all"), ("gqa", "attribute"), ("gqa", "existence"), ("textvqa", "text_reading"),
            ("vqav2", "counting")]


def model_label(cfg: dict) -> str:
    return cfg["model"]["id"].split("/")[-1].removesuffix("-Instruct")


def load_model(config: str) -> tuple[str, pd.DataFrame, list[str]]:
    """Wide frame: one row per shared question, a score column per available setting."""
    cfg = load_config(config)
    df, _ = load_scored(cfg)
    wide = df.pivot_table(index="uid", columns="precision", values="score")[["16bit", "nf4"]]
    meta = df.drop_duplicates("uid").set_index("uid")[["dataset", "capability", "image_id"]]
    manifest = {r["uid"]: r for r in read_manifest(Path(cfg["paths"]["data_dir"]) / "manifest.jsonl")}
    tag = Path(cfg["paths"]["outputs_dir"]).name.removeprefix("main_")
    found = []
    for name, folder in VARIANTS.items():
        path = Path("outputs") / folder.format(m=tag) / "nf4.jsonl"
        if not path.exists():
            continue
        v = pd.read_json(path, lines=True, dtype={"raw_prediction": str}).drop_duplicates("uid", keep="last")
        v = v[v.uid.isin(manifest.keys())]
        wide[name] = pd.Series([score(d, p or "", manifest[u]["answers"])
                                for d, p, u in zip(v.dataset, v.raw_prediction, v.uid)], index=v.uid)
        found.append(name)
    wide = wide.dropna().join(meta)
    wide["cluster"] = wide.dataset + ":" + wide.image_id.astype(str)
    return model_label(cfg), wide, ["nf4", *found]


def table(model: str, w: pd.DataFrame, settings: list[str], n_boot: int) -> pd.DataFrame:
    groups = [("all", "all", w)] + [(d, "all", g) for d, g in w.groupby("dataset")]
    groups += [(d, c, g) for (d, c), g in w.groupby(["dataset", "capability"])]
    rows = []
    for ds, cap, g in groups:
        for s in settings:
            ci = mean_ci(g["16bit"] - g[s], g.cluster, n_boot=n_boot)
            row = {"model": model, "setting": s, "dataset": ds, "capability": cap, "n": len(g),
                   "acc_16bit": 100 * g["16bit"].mean(), "acc": 100 * g[s].mean(),
                   "delta": 100 * ci["mean"], "ci_low": 100 * ci["ci_low"], "ci_high": 100 * ci["ci_high"],
                   "p": ci["p_boot"]}
            if s != "nf4":
                rec = mean_ci(g[s] - g["nf4"], g.cluster, n_boot=n_boot)
                row.update(recovered=100 * rec["mean"], rec_ci_low=100 * rec["ci_low"],
                           rec_ci_high=100 * rec["ci_high"], rec_p=rec["p_boot"])
            rows.append(row)
    out = pd.DataFrame(rows)
    key = out.dataset.map({d: i for i, d in enumerate(DATASET_ORDER)}) * 100 + \
        out.capability.map({c: i for i, c in enumerate(CAP_ORDER)}).fillna(99)
    return out.assign(_k=key).sort_values(["model", "_k"], kind="stable").drop(columns="_k")


def plot(t: pd.DataFrame, path: Path, rows: list[tuple[str, str]] | None, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(t.model))
    keys = rows or list(dict.fromkeys(zip(t.dataset, t.capability)))
    keys = [k for k in keys if ((t.dataset == k[0]) & (t.capability == k[1])).any()]
    settings = [s for s in SETTINGS if s in set(t.setting)]
    label = lambda d, c: DATASET_LABEL[d] if c == "all" else f"{DATASET_LABEL[d]} {c.replace('_', ' ')}"  # noqa: E731
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": TEXT,
                         "font.family": "sans-serif"})
    fig, axes = plt.subplots(1, len(models), figsize=(3.9 * len(models) + 1.8, 0.5 * len(keys) + 1.6),
                             sharey=True, squeeze=False, layout="constrained")
    offs = np.linspace(-0.22, 0.22, len(settings)) if len(settings) > 1 else [0.0]
    sel = t[[(d, c) in keys for d, c in zip(t.dataset, t.capability)]]
    lo, hi = min(sel.ci_low.min(), 0), max(sel.ci_high.max(), 0)
    for ax, model in zip(axes[0], models):
        ax.axvline(0, color=MUTED, lw=1)
        for off, s in zip(offs, settings):
            g = sel[(sel.model == model) & (sel.setting == s)].set_index(["dataset", "capability"])
            g = g.loc[[k for k in keys if k in g.index]]
            ys = np.array([keys.index(k) for k in g.index]) + off
            color, marker = STYLE[s]
            ax.hlines(ys, g.ci_low, g.ci_high, color=color, lw=2)
            ax.scatter(g.delta, ys, s=42, marker=marker, color=color, edgecolor="white", linewidth=1.5,
                       zorder=3, label=s)
        ax.set_title(model, loc="left", color=TEXT, fontsize=11)
        ax.set_xlim(lo - 0.5, hi + 0.5)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Accuracy drop vs 16-bit (points)\n← better than 16-bit · worse than 16-bit →", color=MUTED)
    n_by = sel.groupby(["dataset", "capability"]).n.min()
    axes[0][0].set_yticks(range(len(keys)))
    axes[0][0].set_yticklabels([f"{label(*k)}  (n={n_by[k]})" for k in keys])
    axes[0][0].invert_yaxis()
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, [LEGEND.get(x, x) for x in lab], loc="outside lower center", ncol=len(lab), frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--configs", nargs="+", default=CONFIGS)
    parser.add_argument("--out", default="outputs/components")
    parser.add_argument("--n-boot", type=int, default=5000)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    frames, notes = [], []
    for config in args.configs:
        model, w, settings = load_model(config)
        notes.append(f"{model}: {len(w)} shared questions; settings: {', '.join(settings)}")
        frames.append(table(model, w, settings, args.n_boot))
    t = pd.concat(frames, ignore_index=True)
    t.to_csv(out / "components.csv", index=False)
    plot(t, out / "components", None, "Accuracy drop vs 16-bit by quantized component (95% CI)")
    plot(t, out / "components_key", KEY_ROWS, "Where the 4-bit loss comes from (95% CI)")

    fmt = lambda m, a, b: f"{m:+.1f} [{a:+.1f}, {b:+.1f}]"  # noqa: E731
    v = t.assign(delta_ci=[fmt(*x) for x in zip(t.delta, t.ci_low, t.ci_high)])
    has_rec = v.recovered.notna() if "recovered" in v else pd.Series(False, index=v.index)
    v["recovered_ci"] = ""
    v.loc[has_rec, "recovered_ci"] = [fmt(*x) + f" p={p:.3f}" for *x, p in
                                      zip(v.recovered[has_rec], v.rec_ci_low[has_rec], v.rec_ci_high[has_rec],
                                          v.rec_p[has_rec])]
    cols = ["model", "dataset", "capability", "setting", "n", "acc_16bit", "acc", "delta_ci", "recovered_ci"]
    lines = ["# Where the nf4 loss comes from", "", *[f"- {n}" for n in notes], "",
             "`delta_ci`: accuracy at 16bit minus the setting's, in points (positive = worse than 16bit). "
             "`recovered_ci`: setting minus all-4-bit nf4 (positive = keeping that component at 16bit "
             "helps). 95% CIs and p from a paired bootstrap over images.", "",
             "![key rows](components_key.png)", "", v[cols].round(1).to_markdown(index=False), ""]
    (out / "components.md").write_text("\n".join(lines))
    print("\n".join(lines[:4]))
    print(f"Wrote {out}/components.md, components.csv, components.png, components_key.png")


if __name__ == "__main__":
    main()
