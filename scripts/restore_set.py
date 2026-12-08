"""Restore a question set's images from its manifest (e.g. on Colab, where only the manifest is copied).

Building a set samples questions; restoring doesn't. It takes an existing manifest.jsonl, fetches
the original image bytes of exactly those questions from the same Hugging Face parquet files the
builder read, saves them under the same names, and copies the manifest unchanged. The restored set
is therefore identical to the original (same questions, folds and images), which a rebuild only is
if every library behaves the same.

  python scripts/restore_set.py --config configs/main.yaml --manifest /path/to/manifest.jsonl

Writes <data_dir>/images/ and <data_dir>/manifest.jsonl. Images already on disk are kept.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from collections import defaultdict
from pathlib import Path

from fewerbits.config import load_config
from fewerbits.data import fetch_images, load_candidates, read_manifest, save_record_image


def fingerprint(records: list[dict]) -> str:
    """sha256 of the sorted "uid<TAB>fold" lines (the check in extraexperiments.md)."""
    lines = sorted(f"{r['uid']}\t{r.get('fold')}" for r in records)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def restore(records: list[dict], dataset_cfgs: dict, image_dir: Path) -> int:
    """Save the image of every record whose file is missing; return how many were written."""
    image_dir.mkdir(parents=True, exist_ok=True)
    todo = defaultdict(list)
    for r in records:
        if not (image_dir.parent / r["image_path"]).exists():
            todo[r["dataset"]].append(r)
    written = 0
    for name, recs in todo.items():
        ds_cfg = dataset_cfgs[name]
        copies = [{k: v for k, v in r.items()} for r in recs]
        if name != "gqa":  # GQA images are looked up by image_id; the others by parquet file + row
            where = {c["uid"]: (c["_file"], c["_row"]) for c in load_candidates(name, ds_cfg)}
            missing = [c["uid"] for c in copies if c["uid"] not in where]
            if missing:
                raise SystemExit(f"{name}: {len(missing)} manifest questions not in the source data, "
                                 f"e.g. {missing[:3]}")
            for c in copies:
                c["_file"], c["_row"] = where[c["uid"]]
        fetch_images(name, ds_cfg, copies)
        for c, r in zip(copies, recs):
            c.pop("_file", None)
            c.pop("_row", None)
            saved = save_record_image(c, image_dir)
            if saved["image_path"] != r["image_path"]:
                raise SystemExit(f"{r['uid']}: image saved as {saved['image_path']}, manifest says "
                                 f"{r['image_path']} (different bytes?)")
            written += 1
        print(f"{name}: restored {len(recs)} images")
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/main.yaml")
    parser.add_argument("--manifest", required=True, help="the original manifest.jsonl")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_dir = Path(cfg["paths"]["data_dir"])
    records = read_manifest(Path(args.manifest))
    print(f"{len(records)} questions, fingerprint {fingerprint(records)}")

    written = restore(records, cfg["data"]["datasets"], data_dir / "images")
    target = data_dir / "manifest.jsonl"
    if Path(args.manifest).resolve() != target.resolve():
        shutil.copyfile(args.manifest, target)
    print(f"Wrote {written} images; {target} ready ({len(records)} questions).")


if __name__ == "__main__":
    main()
