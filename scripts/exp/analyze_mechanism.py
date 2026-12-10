"""Analyze experiment 1 (outputs/exp_mech_*): why vision and language quantization errors compound.

Per run (model x question set) and dataset, with paired 95% CIs (bootstrap over images; MMVP pairs):
  interaction   s(L16,V4) + s(L4,V16) - s(L4,V4) - s(L16,V16): > 0 means the two errors compound
  real drop     accuracy lost when the language model gets 4-bit instead of 16-bit visual tokens,
                for the 16-bit LM and for the 4-bit LM (their difference is the interaction)
  noise drop    the same, with 16-bit tokens plus random noise as large as the real error (x1, x3)
  amplification noise drop of the 4-bit LM minus that of the 16-bit LM: > 0 means quantizing the
                language model makes it more fragile to *any* perturbation of its visual input
  structure     real drop minus noise drop (x1), per LM: > 0 means the direction of the
                quantization error matters, not only its size
  margin gap    first-token margin of the 4-bit LM minus the 16-bit LM on identical 16-bit tokens
  drift         per-token relative change of the visual tokens; correlation with nf4 answer flips
Also: agreement of the swapped cells with the separate runs (outputs/exp_visiononly4_*, ...).

  python scripts/exp/analyze_mechanism.py                  # every outputs/exp_mech_* folder
Output: outputs/mechanism/mechanism.md, mechanism.csv, mechanism.png/.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_cv_vision import mmvp_question_index, options_for, predicted_letter, score_mcq  # noqa: E402

from fewerbits.data import read_manifest  # noqa: E402
from fewerbits.results import mean_ci  # noqa: E402
from fewerbits.scoring import clean_prediction, normalize_answer, score  # noqa: E402

VQA = {"gqa", "vqav2", "textvqa"}
TEXT, MUTED, GRID = "#1f2933", "#6b7280", "#e5e7eb"
LM_STYLE = {"16": ("#2f3c7e", "o", "16-bit language model"), "4": ("#f47230", "s", "4-bit language model")}


def load_run(run_dir: Path) -> tuple[pd.DataFrame, dict]:
    meta = json.loads((run_dir / "meta.json").read_text())
    manifest = {r["uid"]: r for r in read_manifest(Path(meta["data_dir"]) / "manifest.jsonl")}
    _RECORDS.update(manifest)
    rows = []
    for line in (run_dir / "mech.jsonl").read_text().splitlines():
        r = json.loads(line)
        rec = manifest.get(r["uid"])
        if rec is None:
            continue
        ds = r["dataset"]
        cluster = (f"mmvp_pair_{(mmvp_question_index(rec) - 1) // 2}" if ds == "mmvp"
                   else f"{ds}:{rec.get('image_id')}")
        row = {"uid": r["uid"], "dataset": ds, "capability": r.get("capability"), "cluster": cluster,
               **{k: v for k, v in r.items() if k.startswith("drift_")}}
        for name, c in r["cells"].items():
            pred = c["raw_prediction"] or ""
            row[f"s_{name}"] = (score(ds, pred, rec["answers"]) if ds in VQA else
                                score_mcq(pred, rec["answers"], rec.get("choices"), rec.get("question", "")))
            row[f"m_{name}"] = c.get("first_token_margin")
            # Multiple choice: compare option letters, so "(b) No" and "b" are the same answer.
            row[f"a_{name}"] = (normalize_answer(clean_prediction(pred)) if ds in VQA else
                                predicted_letter(pred, options_for(rec.get("choices"), rec.get("question", "")))
                                or normalize_answer(clean_prediction(pred)))
            row[f"p_{name}"] = pred
        rows.append(row)
    return pd.DataFrame(rows), meta


def run_label(run_dir: Path, meta: dict) -> tuple[str, str, str]:
    """(model label, question set, model tag) from the folder name exp_mech_<set>_<tag>[__<datasets>]."""
    name = run_dir.name.removeprefix("exp_mech_").split("__")[0]
    qset, tag = ("main", name.removeprefix("main_")) if name.startswith("main_") else \
        ("cv_vision", name.removeprefix("cv_vision_"))
    return meta["model_id"].split("/")[-1].removesuffix("-Instruct"), qset, tag


def ci_row(values, clusters) -> dict:
    c = mean_ci(np.asarray(values, float), clusters)
    return {"mean": 100 * c["mean"], "lo": 100 * c["ci_low"], "hi": 100 * c["ci_high"], "p": c["p_boot"]}


def analyze(w: pd.DataFrame, scales: list[str]) -> dict:
    s = lambda c: w[f"s_{c}"].to_numpy(float)  # noqa: E731
    cl = w.cluster
    out = {"n": len(w)}
    for cname in [c[2:] for c in w.columns if c.startswith("s_")]:
        out[f"acc_{cname}"] = 100 * s(cname).mean()
    out["interaction"] = ci_row(s("L16_V4") + s("L4_V16") - s("L4_V4") - s("L16_V16"), cl)
    out["real_drop_L16"] = ci_row(s("L16_V16") - s("L16_V4"), cl)
    out["real_drop_L4"] = ci_row(s("L4_V16") - s("L4_V4"), cl)
    for sc in scales:
        out[f"noise{sc}_drop_L16"] = ci_row(s("L16_V16") - s(f"L16_N{sc}"), cl)
        out[f"noise{sc}_drop_L4"] = ci_row(s("L4_V16") - s(f"L4_N{sc}"), cl)
        out[f"amplification_noise{sc}"] = ci_row((s("L4_V16") - s(f"L4_N{sc}")) - (s("L16_V16") - s(f"L16_N{sc}")), cl)
    first = scales[0]
    out["structure_L16"] = ci_row((s("L16_V16") - s("L16_V4")) - (s("L16_V16") - s(f"L16_N{first}")), cl)
    out["structure_L4"] = ci_row((s("L4_V16") - s("L4_V4")) - (s("L4_V16") - s(f"L4_N{first}")), cl)
    margin = (w["m_L4_V16"] - w["m_L16_V16"]).astype(float)
    m = mean_ci(margin.to_numpy(), cl)
    out["margin_gap"] = {"mean": m["mean"], "lo": m["ci_low"], "hi": m["ci_high"], "p": m["p_boot"]}
    flip = (w["a_L4_V4"] != w["a_L16_V16"]).astype(float)
    out["nf4_flip_pct"] = 100 * flip.mean()
    if "drift_rel_main" in w and w["drift_rel_main"].nunique() > 1:
        out["drift_mean"] = float(w["drift_rel_main"].mean())
        out["drift_flip_spearman"] = float(w["drift_rel_main"].rank().corr(flip.rank()))
        q = pd.qcut(w["drift_rel_main"].rank(method="first"), 5, labels=False)
        out["flip_pct_low_drift"] = 100 * flip[q == 0].mean()
        out["flip_pct_high_drift"] = 100 * flip[q == 4].mean()
    return out


def _answer_key(uid: str, pred: str, w: pd.DataFrame) -> str:
    """Normalize a reference answer the same way as the cells (option letter for multiple choice)."""
    rec = _RECORDS.get(uid, {})
    if rec.get("dataset") in VQA or not rec:
        return normalize_answer(clean_prediction(pred))
    return (predicted_letter(pred, options_for(rec.get("choices"), rec.get("question", "")))
            or normalize_answer(clean_prediction(pred)))


_RECORDS: dict = {}


REFERENCES = {  # cell -> separate earlier run that should give the same answers
    "main": {"L16_V16": "main_{t}/16bit", "L4_V4": "main_{t}/nf4", "L16_V4": "exp_visiononly4_{t}/nf4",
             "L4_V16": "exp_vision16_{t}/nf4"},
    "cv_vision": {"L16_V16": "exp_cv_vision_{t}/16bit", "L4_V4": "exp_cv_vision_{t}/nf4",
                  "L4_V16": "exp_cv_vision16_{t}/nf4"},
}


def agreement(w: pd.DataFrame, qset: str, tag: str) -> dict:
    out = {}
    for cell_name, ref in REFERENCES[qset].items():
        path = Path("outputs") / f"{ref.format(t=tag)}.jsonl"
        if not path.exists():
            continue
        r = pd.read_json(path, lines=True, dtype={"raw_prediction": str}).drop_duplicates("uid", keep="last")
        ref_ans = r.set_index("uid").raw_prediction.fillna("")
        ref_ans = pd.Series({u: _answer_key(u, p, w) for u, p in ref_ans.items() if u in set(w.uid)}, dtype=object)
        common = w.set_index("uid").join(ref_ans.rename("ref"), how="inner")
        if len(common):
            out[cell_name] = 100 * float((common[f"a_{cell_name}"] == common["ref"]).mean())
    return out


def fmt(d: dict) -> str:
    return f"{d['mean']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]" + (" *" if d["lo"] > 0 or d["hi"] < 0 else "")


def plot(results: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "font.family": "sans-serif", "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": TEXT})
    runs = [r for r in results if r["group"] == "all"]
    fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs) + 1.5, 3.4), sharey=True,
                             squeeze=False, layout="constrained")
    for ax, r in zip(axes[0], runs):
        scales = r["scales"]
        inputs = ["real 4-bit tokens"] + [f"random noise x{sc}" for sc in scales]
        keys = {"16": ["real_drop_L16"] + [f"noise{sc}_drop_L16" for sc in scales],
                "4": ["real_drop_L4"] + [f"noise{sc}_drop_L4" for sc in scales]}
        ax.axvline(0, color=MUTED, lw=1)
        for off, lm in [(-0.15, "16"), (0.15, "4")]:
            color, marker, label = LM_STYLE[lm]
            for i, k in enumerate(keys[lm]):
                d = r[k]
                ax.hlines(i + off, d["lo"], d["hi"], color=color, lw=2)
                ax.scatter(d["mean"], i + off, color=color, marker=marker, s=40, edgecolor="white",
                           linewidth=1.2, zorder=3, label=label if i == 0 else None)
        ax.set_yticks(range(len(inputs)))
        ax.set_yticklabels(inputs)
        ax.invert_yaxis()
        ax.set_title(f"{r['model']} · {r['set']} (n={r['n']})", loc="left", fontsize=11, color=TEXT)
        ax.set_xlabel("Accuracy lost vs the same LM on 16-bit tokens (points)", color=MUTED, fontsize=10)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sd in ("top", "right", "left"):
            ax.spines[sd].set_visible(False)
        ax.tick_params(axis="y", length=0)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="*", help="exp_mech_* folders (default: all under outputs/)")
    parser.add_argument("--out", default="outputs/mechanism")
    args = parser.parse_args()
    dirs = [Path(d) for d in args.runs] or sorted(Path("outputs").glob("exp_mech_*"))
    dirs = [d for d in dirs if (d / "meta.json").exists() and (d / "mech.jsonl").exists()]
    if not dirs:
        raise SystemExit("no finished exp_mech_* runs (meta.json + mech.jsonl)")
    # Chunks of one model x question set (exp_mech_<set>_<model>__<datasets>) are analyzed together.
    runs: dict[str, list[Path]] = {}
    for d in dirs:
        runs.setdefault(d.name.split("__")[0], []).append(d)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results, lines = [], ["# Experiment 1: why vision and language quantization errors compound", "",
                          "Points of accuracy, paired 95% CIs (bootstrap over images; MMVP over pairs); "
                          "`*` = CI excludes 0. Cells: L16/L4 = 16-bit / 4-bit language model, V16/V4 = "
                          "16-bit / 4-bit visual tokens, N = 16-bit tokens + random noise as large as the "
                          "real error (per token).", ""]
    for chunks in runs.values():
        loaded = [load_run(d) for d in chunks]
        w = pd.concat([x[0] for x in loaded], ignore_index=True).drop_duplicates("uid", keep="last")
        meta = loaded[0][1]
        if any(x[1]["noise_scales"] != meta["noise_scales"] for x in loaded):
            raise SystemExit(f"chunks {[d.name for d in chunks]} used different noise scales")
        d = chunks[0]
        model, qset, tag = run_label(d, meta)
        scales = [f"{s:g}" for s in meta["noise_scales"]]
        groups = [("all", w)] + [(ds, g) for ds, g in w.groupby("dataset")] if w.dataset.nunique() > 1 else [("all", w)]
        agree = agreement(w, qset, tag)
        lines += [f"## {model} · {qset} ({len(w)} questions, GPU {meta['environment'].get('gpu')})", ""]
        if agree:
            lines += ["Same answers as the separate earlier runs: " +
                      ", ".join(f"{k} {v:.1f}%" for k, v in agree.items()), ""]
        table = []
        for gname, g in groups:
            r = {"model": model, "set": qset, "group": gname, "scales": scales, **analyze(g, scales)}
            results.append(r)
            table.append({"group": gname, "n": r["n"], "acc 16/16": round(r["acc_L16_V16"], 1),
                          "acc 4/4": round(r["acc_L4_V4"], 1), "interaction": fmt(r["interaction"]),
                          "real drop (LM16 / LM4)": f"{fmt(r['real_drop_L16'])} / {fmt(r['real_drop_L4'])}",
                          **{f"noise x{sc} drop (LM16 / LM4)":
                             f"{fmt(r[f'noise{sc}_drop_L16'])} / {fmt(r[f'noise{sc}_drop_L4'])}" for sc in scales},
                          **{f"amplification x{sc}": fmt(r[f"amplification_noise{sc}"]) for sc in scales},
                          "structure (LM16 / LM4)": f"{fmt(r['structure_L16'])} / {fmt(r['structure_L4'])}",
                          "margin gap": f"{r['margin_gap']['mean']:+.3f} [{r['margin_gap']['lo']:+.3f}, {r['margin_gap']['hi']:+.3f}]",
                          "drift": round(r.get("drift_mean", float("nan")), 3),
                          "drift~flip rho": round(r.get("drift_flip_spearman", float("nan")), 3),
                          "flip % low/high drift": f"{r.get('flip_pct_low_drift', float('nan')):.1f} / "
                                                   f"{r.get('flip_pct_high_drift', float('nan')):.1f}"})
        t = pd.DataFrame(table).set_index("group").T
        lines += [t.to_markdown(), ""]
    flat = pd.json_normalize(results, sep=".")
    flat.drop(columns=["scales"]).to_csv(out / "mechanism.csv", index=False)
    plot(results, out / "mechanism")
    lines += ["![noise vs real error](mechanism.png)", ""]
    (out / "mechanism.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
