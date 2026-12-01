"""RQ2: train a sensitivity router (nf4 -> 16bit) and evaluate routing offline on the test fold.

Label: sensitive = delta > 0, delta = s_16bit - s_nf4 (16bit would have scored higher).
Router inputs come from the nf4 run only (confidence, final-token hidden state) plus question
metadata, so they exist before deciding to run 16bit. Ground truth and 16bit outputs only make labels.

1. Every (feature set x model) is fit on train with a small grid; the grid point with the best val
   PR-AUC is kept. The learned router reported as "learned" is the combination with the best val PR-AUC.
2. Test fold, matched budgets: each policy routes its top b% of test questions to 16bit. Policies:
   random, question type (train mean delta of the capability), nf4 confidence (lowest first-token
   margin first, no training), learned, oracle (true delta). Ties are broken at random in expectation.
   CIs: bootstrap over images, same resamples for every policy, so the differences are paired.
3. Test fold, deployed thresholds: the score threshold that routes b% of val, applied to test.

Outputs (default outputs/rq2_<model>_<low>/): rq2.md, ablation.csv, budgets.csv, comparisons.csv,
deployed.csv, curve.csv, test_predictions.csv, routing_curve.png/.pdf.

Usage:
  python scripts/train_router.py                                 # configs/main.yaml (Qwen3-VL-8B), nf4
  python scripts/train_router.py --config configs/main_qwen25vl7b.yaml
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from fewerbits.config import load_config
from fewerbits.features import load_features
from fewerbits.results import REFERENCE, load_scored, paired
from fewerbits.routing import (CONF_COLS, add_question_features, bootstrap_budget, expected_top_sum,
                               make_router, normalized_area, param_grid, routed_precision_recall,
                               routing_curve)
from fewerbits.sampling import assign_folds

FEATURE_SETS = ["conf", "meta", "hidden", "conf+meta", "conf+meta+hidden"]
MODELS = ["lr", "gbt"]
CURVE_BUDGETS = np.linspace(0, 1, 101)
# Plot styles: categorical slots 1-3 of the reference palette for the three real policies; the
# random and oracle references are neutral and dashed/dotted.
STYLE = {"learned": ("#257de0", "-"), "nf4 confidence": ("#f47230", "-"),
         "question type": ("#00b894", "-"), "random": ("#8c8c8c", ":"), "oracle": ("#3d3d3d", "--")}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


def load_frame(cfg: dict, low: str, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    df, _ = load_scored(cfg)
    pairs = paired(df, low)[["uid", "dataset", "capability", "image_id", "score_ref", "score_low", "delta"]]
    low_rows = df[df.precision == low][["uid", "question", "fold", "latency_s", "n_input_tokens", *CONF_COLS]]
    ref_lat = df[df.precision == REFERENCE][["uid", "latency_s"]].rename(columns={"latency_s": "latency_ref"})
    frame = pairs.merge(low_rows, on="uid").merge(ref_lat, on="uid")
    frame = add_question_features(frame).reset_index(drop=True)
    if frame.fold.isna().all():
        folds = cfg.get("data", {}).get("folds", {"train": 0.6, "val": 0.2, "test": 0.2})
        frame["fold"] = frame.uid.map(assign_folds(frame.to_dict("records"), folds, seed))
        print(f"No folds in the manifest: assigned {frame.fold.value_counts().to_dict()} (grouped by image)")
    _, hidden = load_features(Path(cfg["paths"]["outputs_dir"]), low, frame.uid.tolist())
    frame = pd.concat([frame, pd.DataFrame(hidden, columns=[f"h{i}" for i in range(hidden.shape[1])])],
                      axis=1)
    frame["label"] = (frame.delta > 0).astype(int)
    return frame, hidden


def _ap(y, s):
    from sklearn.metrics import average_precision_score
    return average_precision_score(y, s) if 0 < y.sum() < len(y) else np.nan


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def fit_all(train, val, test, n_hidden: int) -> tuple[pd.DataFrame, dict]:
    rows, fitted = [], {}
    for fs in FEATURE_SETS:
        for model in MODELS:
            best = None
            for params in param_grid(fs, model):
                if params.get("pca", 0) >= min(len(train), n_hidden):
                    continue
                router = make_router(fs, model, n_hidden, params)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    router.fit(train, train.label)
                val_ap = _ap(val.label, router.predict_proba(val)[:, 1])
                key = -np.inf if np.isnan(val_ap) else val_ap
                if best is None or key > best[0]:
                    best = (key, val_ap, params, router)
            _, val_ap, params, router = best
            t0 = time.perf_counter()
            test_scores = router.predict_proba(test)[:, 1]
            ms_per_q = 1000 * (time.perf_counter() - t0) / len(test)
            fitted[(fs, model)] = {"router": router, "val": router.predict_proba(val)[:, 1],
                                   "test": test_scores}
            rows.append({"features": fs, "model": model, "params": params, "val_pr_auc": val_ap,
                         "test_pr_auc": _ap(test.label, test_scores),
                         "test_roc_auc": _auc(test.label, test_scores), "predict_ms_per_q": ms_per_q})
    return pd.DataFrame(rows), fitted


def plot_curves(curves: dict, acc_low: float, acc_ref: float, budgets: list, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "sans-serif"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    x = CURVE_BUDGETS * 100
    for ax, xmax in zip(axes, [100, 100 * max(budgets) + 5]):
        for name, (color, ls) in STYLE.items():
            if name in curves:
                ax.plot(x, curves[name] * 100, color=color, ls=ls, lw=2, label=name, zorder=3)
        for b in budgets:
            ax.axvline(100 * b, color=GRID, lw=1, zorder=1)
        ax.scatter([0, 100], [acc_low * 100, acc_ref * 100], s=40, color=TEXT, edgecolor="white",
                   linewidth=1.5, zorder=4)
        ax.annotate("always nf4", (0, acc_low * 100), xytext=(6, -12), textcoords="offset points",
                    color=MUTED, fontsize=8)
        if xmax >= 100:
            ax.annotate("always 16bit", (100, acc_ref * 100), xytext=(-66, -24),
                        textcoords="offset points", color=MUTED, fontsize=8)
        sel = x <= xmax
        ys = np.concatenate([c[sel] for c in curves.values()]) * 100
        pad = 0.08 * (ys.max() - ys.min() or 1)
        ax.set_xlim(0, xmax)
        ax.set_ylim(ys.min() - pad, ys.max() + pad)
        ax.set_xlabel("Questions routed to 16bit (%)")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("All budgets", loc="left", color=TEXT, fontsize=10)
    axes[1].set_title(f"Zoom: 0-{int(100 * max(budgets)) + 5}%", loc="left", color=TEXT, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/main.yaml")
    parser.add_argument("--low", default="nf4")
    parser.add_argument("--out", default=None)
    parser.add_argument("--budgets", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = load_config(args.config)
    model_name = cfg["model"]["id"].split("/")[-1].removesuffix("-Instruct")
    out = Path(args.out or f"outputs/rq2_{model_name.lower()}_{args.low}")
    out.mkdir(parents=True, exist_ok=True)

    frame, hidden = load_frame(cfg, args.low, args.seed)
    train, val, test = (frame[frame.fold == f].reset_index(drop=True) for f in ["train", "val", "test"])
    fold_stats = frame.groupby("fold").agg(n=("uid", "size"), sensitive=("label", "sum"),
                                           improved=("delta", lambda d: int((d < 0).sum())),
                                           acc_16bit=("score_ref", "mean"), acc_low=("score_low", "mean"))
    fold_stats["sensitive_pct"] = 100 * fold_stats.sensitive / fold_stats.n
    print(fold_stats.round(3).to_string())
    if train.label.sum() < 2:
        raise SystemExit("fewer than 2 sensitive questions in train: nothing to learn")

    ablation, fitted = fit_all(train, val, test, hidden.shape[1])
    best_idx = ablation.val_pr_auc.fillna(-np.inf).idxmax()
    best = (ablation.features[best_idx], ablation.model[best_idx])
    print(f"Learned router: {best[0]} / {best[1]} (val PR-AUC {ablation.val_pr_auc[best_idx]:.3f})")

    # Policies on test: higher score = route to 16bit first.
    cap_mean = train.groupby("capability").delta.mean()
    policies = {
        "random": np.zeros(len(test)),
        "question type": test.capability.map(cap_mean).fillna(train.delta.mean()).to_numpy(),
        "nf4 confidence": -test.first_token_margin.to_numpy(),
        "learned": fitted[best]["test"],
        "oracle": test.delta.to_numpy(),
    }
    val_scores = {"nf4 confidence": -val.first_token_margin.to_numpy(), "learned": fitted[best]["val"]}
    y, d, s_low = test.label.to_numpy(), test.delta.to_numpy(), test.score_low.to_numpy()
    acc_low, acc_ref = s_low.mean(), test.score_ref.mean()

    curves = {name: routing_curve(s, s_low, d, CURVE_BUDGETS) for name, s in policies.items()}
    pd.DataFrame({"budget": CURVE_BUDGETS, **curves}).to_csv(out / "curve.csv", index=False)
    area = {name: normalized_area(c, curves["random"], curves["oracle"]) for name, c in curves.items()}
    for (fs, model), f in fitted.items():
        c = routing_curve(f["test"], s_low, d, CURVE_BUDGETS)
        i = ablation.index[(ablation.features == fs) & (ablation.model == model)][0]
        ablation.loc[i, "test_area_vs_oracle"] = normalized_area(c, curves["random"], curves["oracle"])
        for b in args.budgets:
            ablation.loc[i, f"test_acc@{int(100 * b)}%"] = 100 * routing_curve(f["test"], s_low, d, [b])[0]

    budgets = args.budgets
    boot = bootstrap_budget(policies, s_low, d, test.dataset + ":" + test.image_id.astype(str), budgets,
                            n_boot=args.n_boot, seed=args.seed)
    rows = []
    for name, s in policies.items():
        for j, b in enumerate(budgets):
            acc = routing_curve(s, s_low, d, [b])[0]
            oracle = routing_curve(policies["oracle"], s_low, d, [b])[0]
            gain = boot[name][:, j]
            prec, rec = routed_precision_recall(s, y, b)
            k = b * len(test)
            lat = test.latency_s.mean() + expected_top_sum(s, test.latency_ref, k) / len(test)
            rows.append({"policy": name, "budget_pct": 100 * b, "accuracy": 100 * acc,
                         "gain_pts": 100 * (acc - acc_low), "gain_ci_low": 100 * np.quantile(gain, 0.025),
                         "gain_ci_high": 100 * np.quantile(gain, 0.975),
                         "pct_of_oracle_gain": 100 * (acc - acc_low) / (oracle - acc_low)
                         if oracle > acc_low else np.nan,
                         "precision": prec, "recall": rec, "latency_s_per_q": lat,
                         "area_vs_oracle": area[name]})
    budget_table = pd.DataFrame(rows)

    comps = []
    for other in ["random", "question type", "nf4 confidence"]:
        for j, b in enumerate(budgets):
            diff = boot["learned"][:, j] - boot[other][:, j]
            point = routing_curve(policies["learned"], s_low, d, [b])[0] - \
                routing_curve(policies[other], s_low, d, [b])[0]
            comps.append({"comparison": f"learned - {other}", "budget_pct": 100 * b, "diff_pts": 100 * point,
                          "ci_low": 100 * np.quantile(diff, 0.025), "ci_high": 100 * np.quantile(diff, 0.975),
                          "p_boot": min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))})
    comparisons = pd.DataFrame(comps)

    deployed = []
    for name, vs in val_scores.items():
        for b in budgets:
            thr = np.quantile(vs, 1 - b)
            routed = policies[name] > thr
            acc = np.where(routed, test.score_ref, s_low).mean()
            deployed.append({"policy": name, "target_pct": 100 * b, "threshold": thr,
                             "routed_test_pct": 100 * routed.mean(), "accuracy": 100 * acc,
                             "gain_pts": 100 * (acc - acc_low),
                             "precision": y[routed].mean() if routed.any() else np.nan,
                             "recall": y[routed].sum() / y.sum() if y.sum() else np.nan})
    deployed = pd.DataFrame(deployed)

    preds = test[["uid", "dataset", "capability", "image_id", "question", "score_ref", "score_low",
                  "delta", "label", "first_token_margin"]].copy()
    for name, s in policies.items():
        if name not in ("random", "oracle"):
            preds[f"score_{name.replace(' ', '_')}"] = s

    ablation["params"] = ablation.params.astype(str)
    ablation.to_csv(out / "ablation.csv", index=False)
    budget_table.to_csv(out / "budgets.csv", index=False)
    comparisons.to_csv(out / "comparisons.csv", index=False)
    deployed.to_csv(out / "deployed.csv", index=False)
    preds.to_csv(out / "test_predictions.csv", index=False)
    plot_curves(curves, acc_low, acc_ref, budgets, out / "routing_curve",
                f"{model_name}: test accuracy vs share routed from {args.low} to 16bit "
                f"(learned = {best[0]} / {best[1]})")

    lines = [
        f"# RQ2: routing {args.low} -> 16bit, {model_name}", "",
        f"Config `{args.config}`. Label: sensitive = s_16bit - s_{args.low} > 0. Router inputs: {args.low} "
        "answer confidence, final-token hidden state, question metadata. Fit on train, selected on val "
        "PR-AUC, reported on test.", "",
        "## Folds", "", fold_stats.round(3).to_markdown(), "",
        "## Feature ablation (each row: best grid point on val)", "",
        f"Learned router = best val PR-AUC: **{best[0]} / {best[1]}**. Test base rate (PR-AUC of a "
        f"random scorer): {y.mean():.3f}. `test_area_vs_oracle`: area between the policy's and random's "
        "routing curves over all budgets, as a fraction of the oracle's (1 = oracle, 0 = random).", "",
        ablation.round(3).to_markdown(index=False), "",
        "## Matched budgets (test)", "",
        f"always-{args.low}: {100 * acc_low:.2f}, always-16bit: {100 * acc_ref:.2f}. Gain = accuracy minus "
        f"always-{args.low}, in points, with a 95% CI from a bootstrap over images ({args.n_boot} "
        "resamples). Latency: expected seconds per question for the cascade (nf4 for every question, "
        "plus 16bit for routed ones), router cost excluded (see `predict_ms_per_q`).", "",
        budget_table.round(3).to_markdown(index=False), "",
        "## Learned vs baselines (paired bootstrap, test)", "",
        comparisons.round(3).to_markdown(index=False), "",
        "## Deployed thresholds (set on val, applied to test)", "",
        deployed.round(3).to_markdown(index=False), "",
        "![Routing curve](routing_curve.png)", "",
        "## Notes", "",
        "- Capability labels partly come from dataset annotations (GQA question programs, VQAv2 "
        "answer types), so `question type` and the `meta` features assume the task type is known at "
        "inference. `first_word` and question length are the purely question-derived part.",
        "- Ties in router scores (random, question type) are broken at random in expectation, so those "
        "curves have no sampling noise.",
        f"- Offline evaluation from saved runs. A live cascade keeps both models loaded, so peak memory "
        f"is roughly the sum of the {args.low} and 16bit peaks, unless 16bit is loaded on demand.",
    ]
    (out / "rq2.md").write_text("\n".join(lines))
    print(budget_table[budget_table.policy.isin(["learned", "nf4 confidence", "question type", "oracle"])]
          [["policy", "budget_pct", "accuracy", "gain_pts", "gain_ci_low", "gain_ci_high"]].round(2)
          .to_string(index=False))
    print(f"Wrote {out}/rq2.md and CSVs, routing_curve.png/.pdf")


if __name__ == "__main__":
    main()
