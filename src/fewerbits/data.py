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
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from PIL import Image as PILImage

# GQA's own semantic type of the question program. "obj" questions are all existence checks
# ("Is there food or ice in the photo?"), hence "existence" rather than "object" (audit, 12/1).
GQA_SEMANTIC_TO_CAPABILITY = {
    "rel": "spatial_relational",
    "attr": "attribute",
    "obj": "existence",
    "cat": "category",
    "global": "scene",
}

# VQAv2 labels come from the question wording only (audit, 12/1). VQAv2's `answer_type` is derived
# from the annotators' answers, so using it would leak ground truth into the label (and into the
# router's metadata features); it also put times, ages and heights under counting.
COUNTING_PATTERN = re.compile(r"\bhow many\b|^what (?:is the )?number of\b")
YES_NO_STARTS = {"is", "are", "was", "were", "does", "do", "did", "can", "could", "will", "would",
                 "should", "has", "have", "had", "may", "might", "must", "shall"}


def vqa_question_kind(question: str) -> str:
    """counting ("how many ...", "what number of ..."), yes_no (auxiliary-verb opening without an
    "or" choice), else other."""
    q = question.lower().strip()
    words = re.findall(r"[a-z0-9']+", q)
    if COUNTING_PATTERN.search(q):
        return "counting"
    if words and words[0] in YES_NO_STARTS and not re.search(r"\bor\b", q):
        return "yes_no"
    return "other"


def assign_capability(dataset: str, meta: dict, question: str) -> str:
    """Capability label from what is known before answering: the question (and GQA's program type).

    Analyses recompute labels with this function from the manifest, so a rule change applies to
    existing runs; the `capability` stored in a manifest is the label at build time (it decided
    the sampling quotas).
    """
    if dataset == "textvqa":
        return "text_reading"
    if dataset == "vqav2":
        return vqa_question_kind(question)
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


# ---------------------------------------------------------------------------------------------
# Main set: read whole splits from the Hugging Face parquet files. Metadata columns are read for
# every question; image bytes only for the questions that get picked (see fewerbits.sampling).
# ---------------------------------------------------------------------------------------------

MAIN_FILE_PATTERNS = {
    "vqav2": "data/{split}-*.parquet",
    "textvqa": "data/{split}-*.parquet",
    "gqa": "{questions_config}/*.parquet",
}


def _parquet_files(hf_path: str, pattern: str) -> list[Path]:
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(hf_path, repo_type="dataset", allow_patterns=[pattern]))
    files = sorted(root.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files matching {pattern!r} in {hf_path}")
    return files


def load_candidates(name: str, cfg: dict) -> list[dict]:
    """Every question in the split as a record without image bytes.

    `cfg["files"]` (optional) overrides the parquet glob, e.g. to test on one VQAv2 shard.
    Each record also carries `_file`/`_row`: where its image is, for fetch_images().
    """
    import pyarrow.parquet as pq

    pattern = cfg.get("files") or MAIN_FILE_PATTERNS[name].format(**cfg)
    out = []
    for path in _parquet_files(cfg["hf_path"], pattern):
        if name == "vqav2":
            cols = ["question_id", "image_id", "question", "answers", "answer_type", "question_type",
                    "multiple_choice_answer"]
            for i, r in enumerate(pq.read_table(path, columns=cols).to_pylist()):
                meta = {"question_type": r["question_type"], "answer_type": r["answer_type"],
                        "multiple_choice_answer": r["multiple_choice_answer"]}
                rec = _record("vqav2", cfg["split"], r["question_id"], r["image_id"], r["question"],
                              [a["answer"] for a in r["answers"]], meta, None)
                out.append({**rec, "_file": str(path), "_row": i})
        elif name == "textvqa":
            cols = ["question_id", "image_id", "question", "answers", "image_classes", "ocr_tokens",
                    "image_width", "image_height"]
            for i, r in enumerate(pq.read_table(path, columns=cols).to_pylist()):
                meta = {"image_classes": r["image_classes"], "n_ocr_tokens": len(r["ocr_tokens"] or []),
                        "image_size": [r["image_width"], r["image_height"]]}
                rec = _record("textvqa", cfg["split"], r["question_id"], r["image_id"], r["question"],
                              r["answers"], meta, None)
                out.append({**rec, "_file": str(path), "_row": i})
        elif name == "gqa":
            cols = ["id", "imageId", "question", "answer", "fullAnswer", "groups", "types"]
            for r in pq.read_table(path, columns=cols).to_pylist():
                meta = {**r["types"], "group_global": r["groups"]["global"], "full_answer": r["fullAnswer"]}
                out.append(_record("gqa", cfg["split"], r["id"], r["imageId"], r["question"], [r["answer"]],
                                   meta, None))
        else:
            raise ValueError(f"unknown dataset {name!r}")
    return out


def fetch_images(name: str, cfg: dict, records: list[dict]) -> None:
    """Fill `_image_bytes` (original encoded bytes) for the picked records, in place."""
    import pyarrow.parquet as pq

    if name == "gqa":
        wanted = {r["image_id"] for r in records}
        found = {}
        for path in _parquet_files(cfg["hf_path"], f"{cfg['images_config']}/*.parquet"):
            for r in pq.read_table(path, columns=["id", "image"]).to_pylist():
                if r["id"] in wanted:
                    found[r["id"]] = r["image"]["bytes"]
        missing = wanted - found.keys()
        if missing:
            raise RuntimeError(f"GQA images not found for {len(missing)} ids, e.g. {sorted(missing)[:3]}")
        for r in records:
            r["_image_bytes"] = found[r["image_id"]]
        return

    by_file = defaultdict(list)
    for r in records:
        by_file[r["_file"]].append(r)
    for path, recs in by_file.items():
        images = pq.read_table(path, columns=["image"]).column("image").take([r["_row"] for r in recs])
        for r, img in zip(recs, images.to_pylist()):
            r["_image_bytes"] = img["bytes"]
