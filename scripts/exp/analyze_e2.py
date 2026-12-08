"""Analyze E2: compare 16bit, nf4 (all quantized), and nf4-vision16 (vision tower in 16bit).

Reads main-run 16bit & nf4 outputs (read-only) alongside exp_vision16 nf4 outputs without
copying files into outputs/main_* or mutating tracked outputs.

Outputs (default outputs/exp_vision16_rq1/):
  deltas.csv            per-capability paired Delta = acc_16bit - acc_variant with 95% CIs + Holm
  comparison.csv        side-by-side nf4 vs nf4_vision16 deltas and paired recovery (delta_nf4 - delta_v16)
  resources.csv         footprint, peak memory, latency, GPU, and vision Linear/Linear4bit audit
  delta_comparison.png/.pdf
  e2.md                 markdown summary

Usage:
  python scripts/exp/analyze_e2.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fewerbits.config import load_config
from fewerbits.data import assign_capability, read_manifest
from fewerbits.results import GiB, holm, mean_ci, paired, resources
from fewerbits.scoring import clean_prediction, normalize_answer, score

DATASET_ORDER = ["gqa", "vqav2", "textvqa"]
CAPABILITY_ORDER = [
    "spatial_relational", "attribute", "existence", "category", "scene",
    "yes_no", "counting", "other", "text_reading",
]
DATASET_LABEL = {"gqa": "GQA", "vqav2": "VQAv2", "textvqa": "TextVQA"}
CAPABILITY_LABEL = {
    "spatial_relational": "spatial / relational",
    "yes_no": "yes / no",
    "text_reading": "text reading",
}


def _model_label(cfg: dict) -> str:
    return cfg["model"]["id"].split("/")[-1].removesuffix("-Instruct")


def _load_precision_df(out_dir: Path, precision: str, label: str, manifest: dict | None) -> tuple[pd.DataFrame, dict]:
    jpath = out_dir / f"{precision}.jsonl"
    mpath = out_dir / f"{precision}.meta.json"
    if not jpath.exists():
        raise FileNotFoundError(f"Missing {jpath}")
    df = pd.read_json(jpath, lines=True, dtype={"raw_prediction": str})
    df = df.drop_duplicates("uid", keep="last").copy()
    df["precision"] = label
    df["raw_prediction"] = df["raw_prediction"].fillna("")
    if manifest is not None:
        df["score"] = [score(d, p, manifest[u]["answers"])
                       for d, p, u in zip(df["dataset"], df["raw_prediction"], df["uid"])]
        df["image_id"] = [manifest[u]["image_id"] for u in df["uid"]]
        df["fold"] = [manifest[u].get("fold") for u in df["uid"]]
        df["question"] = [manifest[u].get("question", "") for u in df["uid"]]
        df["capability"] = [assign_capability(d, manifest[u].get("meta", {}),
                                              manifest[u].get("question", ""))
                            for d, u in zip(df["dataset"], df["uid"])]
    else:
        df["image_id"] = df["uid"]
        df["fold"] = None
        df["question"] = ""
    df["answer"] = [normalize_answer(clean_prediction(p)) for p in df["raw_prediction"]]
    meta = json.loads(mpath.read_text()) if mpath.exists() else {}
    return df, meta


def _groups(p: pd.DataFrame):
    yield "all", "all", p
    for ds, g in p.groupby("dataset"):
        yield ds, "all", g
    for (ds, cap), g in p.groupby(["dataset", "capability"]):
        yield ds, cap, g


def _order(df: pd.DataFrame) -> pd.DataFrame:
    ds = {d: i for i, d in enumerate(["all"] + DATASET_ORDER)}
    cap = {c: i for i, c in enumerate(["all"] + CAPABILITY_ORDER)}
    key = df["dataset"].map(ds).fillna(99) * 100 + df["capability"].map(cap).fillna(99)
    sort_cols = [c for c in ["model", "variant", "_k"] if c in df.columns]
    return df.assign(_k=key).sort_values(sort_cols, kind="stable").drop(columns="_k")


def vision_audit(meta: dict) -> dict:
    lc = meta.get("model", {}).get("linear_counts", {})
    vis = lc.get("vision", {})
    return {
        "vision_Linear": int(vis.get("Linear", 0)),
        "vision_Linear4bit": int(vis.get("Linear4bit", 0)),
        "vision_unquantized_ok": int(vis.get("Linear", 0)) > 0 and int(vis.get("Linear4bit", 0)) == 0,
    }


def analyze_models(model_specs: list[tuple[str, str]], n_boot: int = 5000) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    delta_rows, comp_rows, res_frames = [], [], []

    for main_cfg_path, v16_cfg_path in model_specs:
        main_cfg = load_config(main_cfg_path)
        v16_cfg = load_config(v16_cfg_path)
        model = _model_label(main_cfg)

        manifest_path = Path(main_cfg["paths"]["data_dir"]) / "manifest.jsonl"
        manifest = {r["uid"]: r for r in read_manifest(manifest_path)} if manifest_path.exists() else None
        main_out = Path(main_cfg["paths"]["outputs_dir"])
        v16_out = Path(v16_cfg["paths"]["outputs_dir"])

        df16, m16 = _load_precision_df(main_out, "16bit", "16bit", manifest)
        df_nf4, m_nf4 = _load_precision_df(main_out, "nf4", "nf4", manifest)
        df_v16, m_v16 = _load_precision_df(v16_out, "nf4", "nf4_vision16", manifest)

        df_all = pd.concat([df16, df_nf4, df_v16], ignore_index=True)
        metas = {"16bit": m16, "nf4": m_nf4, "nf4_vision16": m_v16}

        res = resources(df_all, metas).reset_index()
        res.insert(0, "model", model)
        for idx, r in res.iterrows():
            aud = vision_audit(metas.get(r["precision"], {}))
            for k, v in aud.items():
                res.loc[idx, k] = v
        res_frames.append(res)

        p_nf4 = paired(df_all, "nf4", reference="16bit")
        p_v16 = paired(df_all, "nf4_vision16", reference="16bit")
        both = p_nf4.merge(
            p_v16[["uid", "score_low", "delta", "answer_changed"]],
            on="uid",
            suffixes=("_nf4", "_v16"),
        )
        both["recovery"] = both["delta_nf4"] - both["delta_v16"]  # >0: vision16 recovered nf4 drop

        for variant, pdf in [("nf4", p_nf4), ("nf4_vision16", p_v16)]:
            for ds, cap, g in _groups(pdf):
                ci = mean_ci(g["delta"], g["dataset"] + ":" + g["image_id"].astype(str), n_boot=n_boot)
                delta_rows.append({
                    "model": model,
                    "variant": variant,
                    "dataset": ds,
                    "capability": cap,
                    "n": len(g),
                    "acc_16bit": float(g["score_ref"].mean()),
                    "acc_variant": float(g["score_low"].mean()),
                    "delta": ci["mean"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "p_boot": ci["p_boot"],
                    "answer_changed_pct": 100.0 * float(g["answer_changed"].mean()),
                })

        for ds, cap, g in _groups(both):
            clusters = g["dataset"] + ":" + g["image_id"].astype(str)
            c_nf4 = mean_ci(g["delta_nf4"], clusters, n_boot=n_boot)
            c_v16 = mean_ci(g["delta_v16"], clusters, n_boot=n_boot)
            c_rec = mean_ci(g["recovery"], clusters, n_boot=n_boot)
            comp_rows.append({
                "model": model,
                "dataset": ds,
                "capability": cap,
                "n": len(g),
                "acc_16bit": float(g["score_ref"].mean()),
                "acc_nf4": float(g["score_low_nf4"].mean()),
                "acc_nf4_vision16": float(g["score_low_v16"].mean()),
                "delta_nf4": c_nf4["mean"],
                "delta_nf4_ci_low": c_nf4["ci_low"],
                "delta_nf4_ci_high": c_nf4["ci_high"],
                "delta_vision16": c_v16["mean"],
                "delta_vision16_ci_low": c_v16["ci_low"],
                "delta_vision16_ci_high": c_v16["ci_high"],
                "recovery": c_rec["mean"],
                "recovery_ci_low": c_rec["ci_low"],
                "recovery_ci_high": c_rec["ci_high"],
                "recovery_p_boot": c_rec["p_boot"],
            })

    deltas_df = pd.DataFrame(delta_rows)
    deltas_df["p_holm"] = np.nan
    is_cap = deltas_df["capability"] != "all"
    for _, idx in deltas_df[is_cap].groupby("model").groups.items():
        deltas_df.loc[idx, "p_holm"] = holm(deltas_df.loc[idx, "p_boot"])

    return _order(deltas_df), _order(pd.DataFrame(comp_rows)), pd.concat(res_frames, ignore_index=True)


def plot_comparison(deltas: pd.DataFrame, out_stem: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = deltas[deltas["capability"] != "all"].copy()
    d = pd.concat([deltas[deltas["dataset"] == "all"], d])
    models = list(dict.fromkeys(d["model"]))
    variants = ["nf4", "nf4_vision16"]
    keys = list(dict.fromkeys(zip(d["dataset"], d["capability"])))
    n_by_key = d.groupby(["dataset", "capability"])["n"].min()

    def label(ds, cap):
        if ds == "all":
            return "All questions"
        return f"{DATASET_LABEL.get(ds, ds)}  {CAPABILITY_LABEL.get(cap, cap)}"

    y_of, y, prev = {}, 0.0, None
    for ds, cap in keys:
        if prev is not None and ds != prev:
            y += 0.6
        y_of[(ds, cap)] = y
        y += 1.0
        prev = ds

    style = {
        "nf4": {"color": "#f47230", "marker": "s", "label": "nf4 (all quantized)"},
        "nf4_vision16": {"color": "#257de0", "marker": "o", "label": "nf4 (vision 16-bit)"},
    }
    fig, axes = plt.subplots(1, len(models), figsize=(3.8 * len(models) + 1.8, 0.32 * y + 1.5),
                             sharey=True, squeeze=False, layout="constrained")
    lo_all = min(d["ci_low"].min(), 0) * 100
    hi_all = max(d["ci_high"].max(), 0) * 100
    pad = 0.05 * (hi_all - lo_all or 1)

    for ax, model in zip(axes[0], models):
        ax.axvline(0, color="#6b6b6b", lw=1, zorder=1)
        for off, var in zip([-0.18, 0.18], variants):
            g = d[(d["model"] == model) & (d["variant"] == var)]
            ys = np.array([y_of[(a, b)] + off for a, b in zip(g["dataset"], g["capability"])])
            st = style[var]
            ax.hlines(ys, g["ci_low"] * 100, g["ci_high"] * 100, color=st["color"], lw=2, zorder=2)
            ax.scatter(g["delta"] * 100, ys, s=36, marker=st["marker"], color=st["color"],
                       edgecolor="white", linewidth=1.3, zorder=3, label=st["label"])
        ax.set_title(model, fontsize=10, loc="left")
        ax.set_xlim(lo_all - pad, hi_all + pad)
        ax.grid(axis="x", color="#e4e4e4", lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Accuracy drop vs 16-bit (points)")

    axes[0][0].set_yticks([y_of[k] for k in keys])
    axes[0][0].set_yticklabels([f"{label(*k)}  (n={n_by_key[k]})" for k in keys])
    axes[0][0].invert_yaxis()
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("E2: Accuracy drop vs 16-bit with and without vision tower quantized (95% CI)",
                 x=0.01, ha="left", fontsize=10)
    fig.savefig(out_stem.with_suffix(".png"), dpi=200)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="outputs/exp_vision16_rq1")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=[
            "configs/main.yaml,configs/exp/vision16_qwen3vl8b.yaml",
            "configs/main_qwen25vl7b.yaml,configs/exp/vision16_qwen25vl7b.yaml",
        ],
        help="main_config,vision16_config pairs",
    )
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = [tuple(p.split(",", 1)) for p in args.pairs]
    deltas, comp, res = analyze_models(specs, n_boot=args.n_boot)

    deltas.to_csv(out / "deltas.csv", index=False)
    comp.to_csv(out / "comparison.csv", index=False)
    res.to_csv(out / "resources.csv", index=False)
    plot_comparison(deltas, out / "delta_comparison")

    comp_md = comp.copy()
    for col in ("acc_16bit", "acc_nf4", "acc_nf4_vision16",
                "delta_nf4", "delta_nf4_ci_low", "delta_nf4_ci_high",
                "delta_vision16", "delta_vision16_ci_low", "delta_vision16_ci_high",
                "recovery", "recovery_ci_low", "recovery_ci_high"):
        comp_md[col] = (100.0 * comp_md[col]).round(2)
    comp_md["recovery_p_boot"] = comp_md["recovery_p_boot"].round(3)

    lines = [
        "# E2: Vision Tower at 16-bit vs Full NF4",
        "",
        "Delta = accuracy(16bit) - accuracy(variant) in points (positive = quantization hurt). "
        "Recovery = delta_nf4 - delta_vision16 (positive = keeping vision in 16-bit reduced the drop).",
        "",
        "## Resources & Vision Module Audit",
        "",
        res.round(3).to_markdown(index=False),
        "",
        "## Headline & Per-Capability Comparison",
        "",
        comp_md[[
            "model", "dataset", "capability", "n",
            "acc_16bit", "acc_nf4", "acc_nf4_vision16",
            "delta_nf4", "delta_vision16", "recovery",
            "recovery_ci_low", "recovery_ci_high", "recovery_p_boot",
        ]].to_markdown(index=False),
        "",
        "![Delta comparison](delta_comparison.png)",
        "",
    ]
    (out / "e2.md").write_text("\n".join(lines))
    print(f"Wrote {out}/e2.md, deltas.csv, comparison.csv, resources.csv, delta_comparison.png/.pdf")


if __name__ == "__main__":
    main()
