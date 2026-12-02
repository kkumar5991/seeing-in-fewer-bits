"""Capability-label audit: sample questions per label for hand-checking, then summarize the marks.

  python scripts/label_audit.py sample      # -> outputs/label_audit/sheet.csv (+ GUIDE.md)
  (fill in the `correct` column: y / n / ?, and `better_label` where the label is wrong)
  python scripts/label_audit.py summarize   # -> outputs/label_audit/summary.md

Labels use the current `assign_capability` rules (the same ones the analyses use), so the audit
measures the labels the results are reported with. Per label, `precision` is the share of checked
questions marked y, with a 95% Wilson interval; `?` rows are excluded from it.
"""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from fewerbits.config import load_config
from fewerbits.data import assign_capability, read_manifest

DEFINITIONS = {
    "gqa/spatial_relational": "The answer hinges on a relation between objects: position (on, left of, "
                              "behind), or an action linking them (holding, wearing).",
    "gqa/attribute": "A property of an object: color, material, size, shape, state, or a comparison of "
                     "properties.",
    "gqa/existence": "Whether some object (possibly with given properties) is in the image.",
    "gqa/category": "Which class or kind an object is (\"which animal is this\", \"what kind of furniture\"), "
                    "or who does something.",
    "gqa/scene": "A property of the whole image: place, room type, weather.",
    "vqav2/yes_no": "Answered by yes or no.",
    "vqav2/counting": "Answering needs counting objects in the image.",
    "vqav2/other": "Anything else: what object, color, activity, time, reading a number, etc.",
    "textvqa/text_reading": "Answering needs reading text in the image.",
}


def top_answers(answers: list[str], k: int = 3) -> str:
    return " | ".join(a for a, _ in Counter(a.strip().lower() for a in answers).most_common(k))


def sample(args, records):
    by_label: dict[str, list[dict]] = {}
    for r in records:
        by_label.setdefault(f"{r['dataset']}/{r['label']}", []).append(r)
    rng = random.Random(args.seed)
    rows = []
    for label in [lab for lab in DEFINITIONS if lab in by_label] + sorted(set(by_label) - set(DEFINITIONS)):
        rs = sorted(by_label[label], key=lambda r: r["uid"])
        for r in rng.sample(rs, min(args.per_label, len(rs))):
            rows.append({"label": label, "question": r["question"], "answers": top_answers(r["answers"]),
                         "gqa_type": r["meta"].get("detailed", "") if r["dataset"] == "gqa" else "",
                         "correct": "", "better_label": "", "note": "", "uid": r["uid"]})
    sheet = args.dir / "sheet.csv"
    if sheet.exists() and not args.force:
        raise SystemExit(f"{sheet} exists (it may hold your marks); pass --force to overwrite")
    pd.DataFrame(rows).to_csv(sheet, index=False)
    guide = ["# Label audit guide", "",
             f"Mark each row of `sheet.csv` ({len(rows)} rows, {args.per_label} per label): "
             "`correct` = **y** if the question fits its label, **n** if not, **?** if unsure. "
             "For **n**, put the right label in `better_label` (one below, or free text) and, if useful, "
             "a short `note`. Judge from the question text; answers are there for context.", "",
             "| label | means |", "|---|---|"]
    guide += [f"| `{k}` | {v} |" for k, v in DEFINITIONS.items()]
    (args.dir / "GUIDE.md").write_text("\n".join(guide) + "\n")
    print(f"Wrote {sheet} ({len(rows)} rows) and {args.dir / 'GUIDE.md'}")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def summarize(args, records):
    sheet = pd.read_csv(args.dir / "sheet.csv", dtype=str).fillna("")
    sheet["correct"] = sheet.correct.str.strip().str.lower()
    unmarked = (sheet.correct == "").sum()
    rows = []
    for label, g in sheet.groupby("label", sort=False):
        y, n = (g.correct == "y").sum(), (g.correct == "n").sum()
        lo, hi = wilson(y, y + n)
        moves = Counter(g.loc[g.correct == "n", "better_label"].str.strip().replace("", "(none given)"))
        rows.append({"label": label, "checked": y + n, "unsure": (g.correct == "?").sum(),
                     "precision": y / (y + n) if y + n else math.nan, "ci_low": lo, "ci_high": hi,
                     "should_be": ", ".join(f"{k} ({v})" for k, v in moves.most_common())})
    table = pd.DataFrame(rows)
    sizes = Counter(f"{r['dataset']}/{r['label']}" for r in records)
    table.insert(1, "n_in_set", table.label.map(sizes))
    wrong = sheet[sheet.correct == "n"][["label", "better_label", "question", "note"]]
    lines = ["# Label audit summary", "",
             f"{len(sheet)} questions, {unmarked} unmarked. Precision = share marked correct among y/n, "
             "95% Wilson interval.", "", table.round(3).to_markdown(index=False), "",
             "## Questions marked wrong", "", wrong.to_markdown(index=False) if len(wrong) else "None.", ""]
    (args.dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines[:5]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=["sample", "summarize"])
    parser.add_argument("--config", default="configs/main.yaml")
    parser.add_argument("--dir", type=Path, default=Path("outputs/label_audit"))
    parser.add_argument("--per-label", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    records = read_manifest(Path(cfg["paths"]["data_dir"]) / "manifest.jsonl")
    for r in records:
        r["label"] = assign_capability(r["dataset"], r.get("meta", {}), r["question"])
    (sample if args.action == "sample" else summarize)(args, records)


if __name__ == "__main__":
    main()
