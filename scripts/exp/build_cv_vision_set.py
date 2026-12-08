"""Build data/cv_vision/manifest.jsonl + images/ from nyu-visionx/CV-Bench and MMVP/MMVP.

Usage:
  python scripts/exp/build_cv_vision_set.py --config configs/exp/cv_vision_qwen3vl8b.yaml
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import shutil
from pathlib import Path

from datasets import Image, load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image as PILImage

from fewerbits.config import load_config
from fewerbits.data import write_manifest


def _save_raw(img_obj, path_stem: Path) -> str:
    if isinstance(img_obj, dict) and img_obj.get("bytes"):
        data = img_obj["bytes"]
        fmt = (PILImage.open(io.BytesIO(data)).format or "png").lower()
        ext = {"jpeg": "jpg"}.get(fmt, fmt)
        path = path_stem.with_suffix(f".{ext}")
        if not path.exists():
            path.write_bytes(data)
        return str(path.relative_to(path.parent.parent))
    if isinstance(img_obj, dict) and img_obj.get("path"):
        src = Path(img_obj["path"])
        path = path_stem.with_suffix(src.suffix or ".png")
        if not path.exists():
            shutil.copy2(src, path)
        return str(path.relative_to(path.parent.parent))
    path = path_stem.with_suffix(".png")
    if not path.exists():
        img_obj.convert("RGB").save(path, format="PNG")
    return str(path.relative_to(path.parent.parent))


def build_cv_bench(cfg: dict, img_dir: Path, seed: int) -> list[dict]:
    ds = load_dataset(cfg["hf_path"], split=cfg["split"]).cast_column("image", Image(decode=False))
    n = min(int(cfg["n"]), len(ds))
    indices = random.Random(seed).sample(range(len(ds)), n)
    out = []
    for i in indices:
        row = ds[i]
        idx = row.get("idx", i)
        task = f"{row.get('type', '2D')}:{row.get('task', 'cv')}"
        prompt = row.get("prompt") or row["question"]
        rel = _save_raw(row["image"], img_dir / f"cvbench_{idx}")
        out.append({
            "uid": f"cvbench:{idx}",
            "dataset": "cv_bench",
            "image_id": f"cvbench_{idx}",
            "question": prompt,
            "choices": list(row.get("choices") or []),
            "answers": [str(row["answer"])],
            "capability": task,
            "image_path": rel,
        })
    return out


def build_mmvp(cfg: dict, img_dir: Path, seed: int) -> list[dict]:
    ds = load_dataset(cfg["hf_path"], split=cfg["split"]).cast_column("image", Image(decode=False))
    q_by_idx = {}
    if "Question" not in ds.column_names and "question" not in ds.column_names:
        csv_path = hf_hub_download(cfg["hf_path"], filename="Questions.csv", repo_type="dataset")
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                idx_val = int(row.get("Index", row.get("index", len(q_by_idx) + 1)))
                q_by_idx[idx_val] = row

    n = min(int(cfg["n"]), len(ds))
    indices = random.Random(seed).sample(range(len(ds)), n)
    out = []
    for i in indices:
        row = ds[i]
        img_path = row["image"].get("path") if isinstance(row["image"], dict) else None
        stem = Path(img_path).stem if img_path else ""
        q_idx = int(stem) if stem.isdigit() else (i + 1)
        meta = q_by_idx.get(q_idx) or q_by_idx.get(i + 1) or row
        q_text = meta.get("Question") or meta.get("question", "")
        opts = meta.get("Options") or meta.get("options", "")
        ans = meta.get("Correct Answer") or meta.get("answer") or meta.get("Answer", "")
        prompt = f"{q_text}\n{opts}".strip() if opts else q_text
        rel = _save_raw(row["image"], img_dir / f"mmvp_{i}")
        out.append({
            "uid": f"mmvp:{i}",
            "dataset": "mmvp",
            # Pairs are MMVP questions (1, 2), (3, 4), ...; `i` is the dataset row, which follows
            # file-name order ("1.jpg", "10.jpg", ...), so pair by q_idx, not by i (fixed 12/8).
            "image_id": f"mmvp_pair_{(q_idx - 1) // 2}",
            "q_idx": q_idx,
            "question": prompt,
            "choices": [],
            "answers": [str(ans)],
            "capability": "visual_pattern",
            "image_path": rel,
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/exp/cv_vision_qwen3vl8b.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg["paths"]["data_dir"])
    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.jsonl"
    if manifest_path.exists():
        print(f"{manifest_path} already exists; skipping rebuild.")
        return

    seed = int(cfg["cv_vision"].get("seed", 0))
    records = []
    records.extend(build_cv_bench(cfg["cv_vision"]["cv_bench"], img_dir, seed))
    records.extend(build_mmvp(cfg["cv_vision"]["mmvp"], img_dir, seed))
    write_manifest(records, manifest_path)
    print(f"Wrote {len(records)} CV benchmark questions to {manifest_path}")


if __name__ == "__main__":
    main()
