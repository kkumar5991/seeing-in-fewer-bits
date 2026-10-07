"""Dataset adapters that turn GQA / VQAv2 / TextVQA rows into one record schema.

Every record is a dict with:
    uid, dataset, split, question_id, image_id, question, answers (list[str]),
    capability, meta (dataset-specific fields), image_path (set once saved).

Images are kept as their original encoded bytes (no re-encoding) so all
precisions see byte-identical inputs; TextVQA in particular is sensitive to
JPEG artifacts.
"""

from __future__ import annotations

import io
import json
import random
from collections.abc import Iterator
from pathlib import Path

from PIL import Image as PILImage

GQA_SEMANTIC_TO_CAPABILITY = {
    "rel": "spatial_relational",
    "attr": "attribute",
    "obj": "object",
    "cat": "category",
    "global": "scene",
}


def assign_capability(dataset: str, meta: dict, question: str) -> str:
    """Provisional capability label. To be audited and refined in Week 2."""
    if dataset == "textvqa":
        return "text_reading"
    if dataset == "vqav2":
        if meta.get("answer_type") == "number" or question.lower().startswith("how many"):
            return "counting"
        if meta.get("answer_type") == "yes/no":
            return "yes_no"
        return "other"
    if dataset == "gqa":
        return GQA_SEMANTIC_TO_CAPABILITY.get(meta.get("semantic", ""), "other")
    raise ValueError(f"unknown dataset {dataset!r}")


def _record(dataset, split, qid, image_id, question, answers, meta, image_bytes):
    return {
        "uid": f"{dataset}:{qid}",
        "dataset": dataset,
        "split": split,
        "question_id": str(qid),
        "image_id": str(image_id),
        "question": question,
        "answers": list(answers),
        "capability": assign_capability(dataset, meta, question),
        "meta": meta,
        "_image_bytes": image_bytes,
    }


def _raw_image_column(ds):
    from datasets import Image

    return ds.cast_column("image", Image(decode=False))


def sample_vqav2(cfg: dict, seed: int) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset(cfg["hf_path"], split=cfg["split"], streaming=True)
    ds = _raw_image_column(ds).shuffle(seed=seed, buffer_size=cfg.get("shuffle_buffer", 1000))
    for row in ds.take(cfg["n"]):
        meta = {"question_type": row["question_type"], "answer_type": row["answer_type"],
                "multiple_choice_answer": row["multiple_choice_answer"]}
        yield _record("vqav2", cfg["split"], row["question_id"], row["image_id"], row["question"],
                      [a["answer"] for a in row["answers"]], meta, row["image"]["bytes"])


def sample_textvqa(cfg: dict, seed: int) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset(cfg["hf_path"], split=cfg["split"], streaming=True)
    ds = _raw_image_column(ds).shuffle(seed=seed, buffer_size=cfg.get("shuffle_buffer", 1000))
    for row in ds.take(cfg["n"]):
        meta = {"image_classes": row["image_classes"]}
        yield _record("textvqa", cfg["split"], row["question_id"], row["image_id"], row["question"],
                      row["answers"], meta, row["image"]["bytes"])


def sample_gqa(cfg: dict, seed: int) -> Iterator[dict]:
    from datasets import load_dataset

    questions = load_dataset(cfg["hf_path"], cfg["questions_config"], split=cfg["split"])
    idx = random.Random(seed).sample(range(len(questions)), cfg["n"])
    rows = [questions[i] for i in idx]
    wanted = {r["imageId"] for r in rows}

    images = _raw_image_column(load_dataset(cfg["hf_path"], cfg["images_config"], split=cfg["split"]))
    image_bytes = {}
    for row in images:
        if row["id"] in wanted:
            image_bytes[row["id"]] = row["image"]["bytes"]
    missing = wanted - image_bytes.keys()
    if missing:
        raise RuntimeError(f"GQA images not found for {len(missing)} ids, e.g. {sorted(missing)[:3]}")

    for r in rows:
        meta = {**r["types"], "group_global": r["groups"]["global"], "full_answer": r["fullAnswer"]}
        yield _record("gqa", cfg["split"], r["id"], r["imageId"], r["question"], [r["answer"]],
                      meta, image_bytes[r["imageId"]])


SAMPLERS = {"gqa": sample_gqa, "vqav2": sample_vqav2, "textvqa": sample_textvqa}


def save_record_image(record: dict, image_dir: Path) -> dict:
    """Write the record's raw image bytes to disk and replace them with a relative path."""
    data = record.pop("_image_bytes")
    fmt = (PILImage.open(io.BytesIO(data)).format or "jpeg").lower()
    ext = {"jpeg": "jpg"}.get(fmt, fmt)
    path = image_dir / f"{record['dataset']}_{record['image_id']}.{ext}"
    if not path.exists():
        path.write_bytes(data)
    record["image_path"] = str(path.relative_to(image_dir.parent))
    return record


def write_manifest(records: list[dict], path: Path) -> None:
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def read_manifest(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_image(record: dict, manifest_dir: Path) -> PILImage.Image:
    return PILImage.open(manifest_dir / record["image_path"]).convert("RGB")
