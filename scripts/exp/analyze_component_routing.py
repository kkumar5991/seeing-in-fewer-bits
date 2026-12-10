"""Component-level routing: send the least-confident nf4 answers to a full 16-bit model, or to just a
16-bit vision tower (language model stays 4-bit), using the experiment-1 runs (outputs/exp_mech_*).

Both fallbacks are cells those runs already recorded for every question: L16_V16 (full 16-bit) and
L4_V16 (4-bit LM + 16-bit visual tokens). Routing score = minus the nf4 first-token margin (no
training). Gain = routed accuracy minus nf4, in points, with a 95% CI (bootstrap over images).
For CV-Bench/MMVP the margin also reflects answer format ("(b)" vs "b").

  python scripts/exp/analyze_component_routing.py      -> outputs/mechanism/component_routing.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_mechanism as am  # noqa: E402

from fewerbits.routing import bootstrap_budget, routing_curve  # noqa: E402

BUDGETS = [0.1, 0.2, 0.3, 1.0]
TARGETS = {"full 16-bit": "s_L16_V16", "16-bit vision tower only": "s_L4_V16"}


def main():
    runs: dict[str, list] = {}
    for d in sorted(Path("outputs").glob("exp_mech_*")):
        if (d / "meta.json").exists():
            w, meta = am.load_run(d)
            runs.setdefault(d.name.split("__")[0], []).append((w, meta, d))
    rows = []
    for key, parts in runs.items():
        w = pd.concat([p[0] for p in parts], ignore_index=True).drop_duplicates("uid")
        model, qset, _ = am.run_label(parts[0][2], parts[0][1])
        s4 = w.s_L4_V4.to_numpy(float)
        score = -w.m_L4_V4.astype(float).to_numpy()
        for name, col in TARGETS.items():
            delta = w[col].to_numpy(float) - s4
            acc = routing_curve(score, s4, delta, BUDGETS)
            oracle = routing_curve(delta, s4, delta, BUDGETS)
            boot = bootstrap_budget({"c": score}, s4, delta, w.cluster, BUDGETS, n_boot=2000)["c"]
            for j, b in enumerate(BUDGETS):
                lo, hi = np.quantile(100 * boot[:, j], [0.025, 0.975])
                rows.append({"model": model, "set": qset, "n": len(w), "route to": name, "budget %": int(100 * b),
                             "gain (pts)": round(100 * (acc[j] - s4.mean()), 2), "ci low": round(lo, 2),
                             "ci high": round(hi, 2), "oracle gain (pts)": round(100 * (oracle[j] - s4.mean()), 2)})
    t = pd.DataFrame(rows)
    out = Path("outputs/mechanism")
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "component_routing.csv", index=False)
    md = ["# Component-level routing", "", __doc__.split("\n\n")[1].replace("\n", " "), "", t.to_markdown(index=False), ""]
    (out / "component_routing.md").write_text("\n".join(md))
    print(t[t["budget %"] == 20].to_string(index=False))


if __name__ == "__main__":
    main()
