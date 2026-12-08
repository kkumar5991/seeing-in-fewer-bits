"""Run one precision over data/cv_vision/manifest.jsonl (CV-Bench + MMVP).

Usage:
  python scripts/exp/run_cv_vision.py --config configs/exp/cv_vision_qwen3vl8b.yaml --precision 16bit
  python scripts/exp/run_cv_vision.py --config configs/exp/cv_vision_qwen3vl8b.yaml --precision nf4
"""

from __future__ import annotations

import argparse
import json
import platform
import signal
import sys
from pathlib import Path

import torch
import transformers

from fewerbits.config import load_config
from fewerbits.data import load_image, read_manifest
from fewerbits.model import PRECISIONS, VQAModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_cv_vision import score_mcq  # noqa: E402


def load_done(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    good, bad = [], 0
    for line in out_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            good.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    if bad:
        out_path.write_text("".join(json.dumps(r) + "\n" for r in good))
    return {r["uid"] for r in good}


def environment() -> dict:
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
    }
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_total_mem_bytes"] = torch.cuda.get_device_properties(0).total_memory
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/exp/cv_vision_qwen3vl8b.yaml")
    parser.add_argument("--precision", required=True, choices=PRECISIONS)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg["paths"]["data_dir"])
    records = read_manifest(data_dir / "manifest.jsonl")[: args.limit]
    out_dir = Path(cfg["paths"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.precision}.jsonl"
    meta_path = out_dir / f"{args.precision}.meta.json"

    done = load_done(out_path)
    todo = [r for r in records if r["uid"] not in done]
    print(f"[cv_vision/{args.precision}] {len(done)} done, {len(todo)} to run", flush=True)
    if not todo and meta_path.exists():
        print(f"Complete; skipping ({meta_path} exists)")
        return

    gen = cfg["generation"]
    vqa = VQAModel(
        cfg["model"]["id"],
        args.precision,
        processor_kwargs=cfg["model"].get("processor_kwargs"),
        skip_modules=cfg["quantization"].get("skip_modules"),
        nf4_double_quant=cfg["quantization"].get("nf4_double_quant", False),
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
        prompt_suffix=gen["prompt_suffix"],
        max_new_tokens=gen["max_new_tokens"],
        repetition_penalty=gen.get("repetition_penalty", 1.0),
    )

    if todo:
        warm_img = load_image(todo[0], data_dir)
        for _ in range(gen.get("warmup_steps", 2)):
            vqa.answer(warm_img, todo[0]["question"])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    flush_every = gen.get("flush_every", 25)
    rows: list[dict] = []

    def flush():
        if not rows:
            return
        with out_path.open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        rows.clear()

    def on_sigterm(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        sys.exit(143)

    signal.signal(signal.SIGTERM, on_sigterm)
    try:
        for i, rec in enumerate(todo, 1):
            res = vqa.answer(load_image(rec, data_dir), rec["question"])
            res.pop("hidden_state", None)
            rows.append({
                "uid": rec["uid"],
                "dataset": rec["dataset"],
                "capability": rec["capability"],
                **res,
                "score": score_mcq(res["raw_prediction"], rec["answers"], rec.get("choices"),
                                   rec.get("question", "")),
            })
            if len(rows) >= flush_every:
                flush()
            if i % 25 == 0 or i == len(todo):
                print(f"[cv_vision/{args.precision}] {i}/{len(todo)} pred={res['raw_prediction']!r}", flush=True)
    finally:
        flush()

    meta = {
        "model_id": cfg["model"]["id"],
        "config": cfg,
        "environment": environment(),
        "model": vqa.describe(),
        "inference_peak_mem_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "n_records": len(records),
    }
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    print(f"Wrote {out_path} and {meta_path}", flush=True)


if __name__ == "__main__":
    main()
