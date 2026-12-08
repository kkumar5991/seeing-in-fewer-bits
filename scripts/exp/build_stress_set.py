"""Build data/stress/manifest.jsonl + images/ from ChartQA (test) and HallusionBench (image).

Run on the CPU partition (n2c48m24) before submitting the A100 job.

Usage:
  python scripts/exp/build_stress_set.py --config configs/exp/stress_qwen3vl8b.yaml
"""

from __future__ import annotations

import argparse
import io
import random
from pathlib import Path

from datasets import Image, load_dataset
from PIL import Image as PILImage

from fewerbits.config import load_config
from fewerbits.data import write_manifest


def _save_pil(img: PILImage.Image, path: Path) -> str:
    if not path.exists():
        img.convert("RGB").save(path, format="PNG")
    return str(path.relative_to(path.parent.parent))


def _save_raw(img_obj, path_stem: Path) -> str:
    if isinstance(img_obj, dict) and img_obj.get("bytes"):
        data = img_obj["bytes"]
        fmt = (PILImage.open(io.BytesIO(data)).format or "png").lower()
        ext = {"jpeg": "jpg"}.get(fmt, fmt)
        path = path_stem.with_suffix(f".{ext}")
        if not path.exists():
            path.write_bytes(data)
        return str(path.relative_to(path.parent.parent))
    path = path_stem.with_suffix(".png")
    return _save_pil(img_obj, path)


def build_chartqa(cfg: dict, img_dir: Path, seed: int) -> list[dict]:
    ds = load_dataset(cfg["hf_path"], split=cfg["split"]).cast_column("image", Image(decode=False))
    n = min(int(cfg["n"]), len(ds))
    indices = random.Random(seed).sample(range(len(ds)), n)
    out = []
    for i in indices:
        row = ds[i]
        qid = str(row.get("id", i))
        answers = row.get("label") if "label" in row else row.get("answers", [])
        if isinstance(answers, str):
            answers = [answers]
        cap = str(row.get("human_or_machine", "chartqa"))
        rel = _save_raw(row["image"], img_dir / f"chartqa_{i}")
        out.append({
            "uid": f"chartqa:{qid}",
            "dataset": "chartqa",
            "image_id": f"chartqa_{i}",
            "question": row.get("query") or row["question"],
            "answers": list(answers),
            "capability": cap,
            "image_path": rel,
        })
    return out


def build_hallusion(cfg: dict, img_dir: Path, seed: int) -> list[dict]:
    ds = load_dataset(cfg["hf_path"], split=cfg["split"]).cast_column("image", Image(decode=False))
    n = min(int(cfg["n"]), len(ds))
    indices = random.Random(seed).sample(range(len(ds)), n)
    out = []
    for i in indices:
        row = ds[i]
        fig = str(row.get("figure_id", i))
        set_id = str(row.get("set_id", "0"))
        qid = str(row.get("question_id", i))
        gt = str(row["gt_answer"]).strip().lower()
        if gt == "1":
            gt = "yes"
        elif gt == "0":
            gt = "no"
        cap = str(row.get("category") or "hallusion")
        rel = _save_raw(row["image"], img_dir / f"hallusion_{set_id}_{fig}")
        out.append({
            "uid": f"hallusion:{set_id}_{fig}_{qid}",
            "dataset": "hallusion",
            "image_id": f"hallusion_{set_id}_{fig}",
            "question": row["question"],
            "answers": [gt],
            "capability": cap,
            "image_path": rel,
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/exp/stress_qwen3vl8b.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg["paths"]["data_dir"])
    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.jsonl"
    if manifest_path.exists():
        print(f"{manifest_path} already exists; skipping rebuild.")
        return

    seed = int(cfg["stress"].get("seed", 0))
    records = []
    records.extend(build_chartqa(cfg["stress"]["chartqa"], img_dir, seed))
    records.extend(build_hallusion(cfg["stress"]["hallusion"], img_dir, seed))
    write_manifest(records, manifest_path)
    print(f"Wrote {len(records)} stress-test questions to {manifest_path}")


if __name__ == "__main__":
    main()
