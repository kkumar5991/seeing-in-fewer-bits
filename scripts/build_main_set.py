"""Build the main study set: stratified questions from full splits, images saved once,
image-grouped train/val/test folds written into the manifest (`fold` field).

Usage: python scripts/build_main_set.py --config configs/main.yaml
Rebuilding with the same config gives the same set. Delete data/main/ first to rebuild.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from fewerbits.config import load_config
from fewerbits.data import fetch_images, load_candidates, read_manifest, save_record_image, write_manifest
from fewerbits.sampling import assign_folds, pick_stratified


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    dcfg = cfg["data"]

    data_dir = Path(cfg["paths"]["data_dir"])
    manifest = data_dir / "manifest.jsonl"
    if manifest.exists():
        raise SystemExit(f"{manifest} exists. Delete {data_dir} to rebuild.")
    image_dir = data_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    exclude = set()
    for path in dcfg.get("exclude_manifests") or []:
        if Path(path).exists():
            exclude |= {r["uid"] for r in read_manifest(Path(path))}
        else:
            print(f"Note: {path} not found, nothing excluded from it")
    print(f"Excluding {len(exclude)} questions from earlier sets")

    records, shortfalls = [], {}
    for name, ds_cfg in dcfg["datasets"].items():
        cands = load_candidates(name, ds_cfg)
        avail = Counter(c["capability"] for c in cands)
        print(f"{name}: {len(cands)} questions, {len({c['image_id'] for c in cands})} images; "
              f"by capability {dict(avail)}")
        picked, short = pick_stratified(cands, ds_cfg["quotas"], dcfg["seed"],
                                        ds_cfg.get("max_per_image"), exclude)
        recs = [cands[i] for i in picked]
        if short:
            shortfalls[name] = short
            print(f"  WARNING: quotas not met for {name}: {short}")
        fetch_images(name, ds_cfg, recs)
        for r in recs:
            r.pop("_file", None)
            r.pop("_row", None)
            records.append(save_record_image(r, image_dir))
        print(f"  picked {len(recs)} from {len({r['image_id'] for r in recs})} images")

    uids = [r["uid"] for r in records]
    assert len(uids) == len(set(uids)), "duplicate uids"
    folds = assign_folds(records, dcfg["folds"], dcfg["seed"])
    for r in records:
        r["fold"] = folds[r["uid"]]
    write_manifest(records, manifest)

    df = pd.DataFrame([{k: r[k] for k in ("dataset", "capability", "fold", "image_id")} for r in records])
    leaks = df.groupby(["dataset", "image_id"]).fold.nunique().gt(1).sum()
    assert leaks == 0, f"{leaks} images span two folds"
    counts = pd.crosstab([df.dataset, df.capability], df.fold, margins=True)[list(dcfg["folds"]) + ["All"]]
    images = df.drop_duplicates(["dataset", "image_id"]).pivot_table(
        index="dataset", columns="fold", values="image_id", aggfunc="count")[list(dcfg["folds"])]
    report = "\n".join([f"# Main set: {len(records)} questions ({args.config})", "",
                        "## Questions per capability and fold", "", counts.to_markdown(), "",
                        "## Images per fold", "", images.to_markdown(), "",
                        f"Unmet quotas: {json.dumps(shortfalls) if shortfalls else 'none'}", ""])
    (data_dir / "README.md").write_text(report)
    print(f"\nWrote {len(records)} records to {manifest}\n\n{report}")


if __name__ == "__main__":
    main()
