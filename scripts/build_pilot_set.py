"""Sample the pilot questions once and save images + a manifest, so every precision sees identical inputs.

Usage: python scripts/build_pilot_set.py --config configs/pilot.yaml
"""

import argparse
from collections import Counter
from pathlib import Path


from fewerbits.config import load_config
from fewerbits.data import SAMPLERS, save_record_image, write_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    data_dir = Path(cfg["paths"]["data_dir"])
    image_dir = data_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for name, ds_cfg in cfg["data"]["datasets"].items():
        print(f"Sampling {ds_cfg['n']} from {name} ({ds_cfg['hf_path']}, {ds_cfg['split']})")
        for rec in SAMPLERS[name](ds_cfg, cfg["data"]["seed"]):
            records.append(save_record_image(rec, image_dir))

    uids = [r["uid"] for r in records]
    assert len(uids) == len(set(uids)), "duplicate uids in pilot set"

    manifest = data_dir / "manifest.jsonl"
    write_manifest(records, manifest)
    print(f"Wrote {len(records)} records to {manifest}")
    for (ds, cap), n in sorted(Counter((r["dataset"], r["capability"]) for r in records).items()):
        print(f"  {ds:8s} {cap:20s} {n}")


if __name__ == "__main__":
    main()
