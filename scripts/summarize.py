"""Compare precisions: per-dataset and per-capability scores, paired deltas, answer transitions, resources.

Scores are recomputed from raw predictions, so scoring fixes apply without re-running inference.
A quick per-config check after a run; scripts/analyze_rq1.py does the full RQ1 analysis.

Usage: python scripts/summarize.py --config configs/pilot.yaml
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from fewerbits.config import load_config
from fewerbits.results import REFERENCE, load_scored, mean_ci, paired, resources


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out_dir = Path(cfg["paths"]["outputs_dir"])

    df, metas = load_scored(cfg)
    df.drop(columns=["answer"]).to_csv(out_dir / "scored.csv", index=False)

    lines = [f"# Summary: {cfg['model']['id']}", "", f"Config `{args.config}`, outputs `{out_dir}`.", ""]

    lines += ["## Score by dataset", "",
              df.pivot_table(index="dataset", columns="precision", values="score", aggfunc="mean")
              .round(4).to_markdown(), ""]
    lines += ["## Score by capability", "",
              df.pivot_table(index=["dataset", "capability"], columns="precision", values="score",
                             aggfunc="mean").round(4).to_markdown(), ""]
    lines += ["## Questions per capability", "",
              df[df.precision == df.precision.iloc[0]].groupby(["dataset", "capability"]).size()
              .rename("n").to_frame().to_markdown(), ""]

    precisions = sorted(df.precision.unique())
    if REFERENCE in precisions:
        rows = []
        for low in [p for p in precisions if p != REFERENCE]:
            for ds, g in paired(df, low).groupby("dataset"):
                ci = mean_ci(g.delta, g.image_id)
                rows.append({"low_precision": low, "dataset": ds, "n": len(g),
                             "mean_delta": ci["mean"], "ci95_low": ci["ci_low"], "ci95_high": ci["ci_high"],
                             "degraded": int((g.delta > 0).sum()), "improved": int((g.delta < 0).sum()),
                             "unchanged": int((g.delta == 0).sum()),
                             "answer_changed": int(g.answer_changed.sum())})
        lines += [f"## Paired change vs {REFERENCE} (Delta = s_16bit - s_low; positive = quantization hurt)", "",
                  "95% CIs: bootstrap over images.", "",
                  pd.DataFrame(rows).round(4).to_markdown(index=False), ""]

    lines += ["## Resources", "", resources(df, metas).round(3).to_markdown(), ""]

    for p, m in metas.items():
        lines += [f"## Linear layers by component ({p})", "",
                  "```", json.dumps(m["model"]["linear_counts"], indent=2), "```", ""]

    summary = "\n".join(lines)
    (out_dir / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
