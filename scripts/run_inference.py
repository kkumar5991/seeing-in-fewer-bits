"""Run one precision over a manifest and save per-question outputs plus run metadata.

Run each precision in its own process so peak-memory numbers are not polluted
by a previously loaded model.

Usage: python scripts/run_inference.py --config configs/pilot.yaml --precision nf4
"""

import argparse
import json
import platform
from pathlib import Path

import torch
import transformers
import yaml

from fewerbits.data import load_image, read_manifest
from fewerbits.model import PRECISIONS, VQAModel
from fewerbits.scoring import score


def environment() -> dict:
    env = {"python": platform.python_version(), "torch": torch.__version__,
           "transformers": transformers.__version__, "cuda": torch.version.cuda}
    try:
        import bitsandbytes

        env["bitsandbytes"] = bitsandbytes.__version__
    except ImportError:
        env["bitsandbytes"] = None
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_total_mem_bytes"] = torch.cuda.get_device_properties(0).total_memory
    return env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--precision", required=True, choices=PRECISIONS)
    parser.add_argument("--limit", type=int, default=None, help="only run the first N questions")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))

    data_dir = Path(cfg["paths"]["data_dir"])
    records = read_manifest(data_dir / "manifest.jsonl")[: args.limit]
    out_dir = Path(cfg["paths"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.precision}.jsonl"

    # Resume support for preempted jobs.
    done = set()
    if out_path.exists():
        done = {json.loads(line)["uid"] for line in out_path.open() if line.strip()}
    todo = [r for r in records if r["uid"] not in done]
    print(f"{len(done)} already done, {len(todo)} to run")

    gen = cfg["generation"]
    vqa = VQAModel(
        cfg["model"]["id"], args.precision,
        processor_kwargs=cfg["model"].get("processor_kwargs"),
        skip_modules=cfg["quantization"].get("skip_modules"),
        nf4_double_quant=cfg["quantization"].get("nf4_double_quant", False),
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
        prompt_suffix=gen["prompt_suffix"],
        max_new_tokens=gen["max_new_tokens"],
    )

    if todo:
        warm_image = load_image(todo[0], data_dir)
        for _ in range(gen.get("warmup_steps", 0)):
            vqa.answer(warm_image, todo[0]["question"])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with out_path.open("a") as f:
        for i, rec in enumerate(todo, 1):
            result = vqa.answer(load_image(rec, data_dir), rec["question"])
            row = {"uid": rec["uid"], "dataset": rec["dataset"], "capability": rec["capability"],
                   **result, "score": score(rec["dataset"], result["raw_prediction"], rec["answers"])}
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"[{args.precision}] {i}/{len(todo)}  last: {rec['question']!r} -> "
                      f"{result['raw_prediction']!r} (score {row['score']:.2f})")

    meta = {
        "model_id": cfg["model"]["id"],
        "config": cfg,
        "environment": environment(),
        "model": vqa.describe(),
        "inference_peak_mem_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "n_records": len(records),
        "resumed_from": len(done),
    }
    (out_dir / f"{args.precision}.meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"Wrote {out_path} and metadata")


if __name__ == "__main__":
    main()
